// Copyright (c) 2013-2018 Commissariat à l'énergie atomique et aux énergies alternatives (CEA)
// Copyright (c) 2013-2018 Centre national de la recherche scientifique (CNRS)
// Copyright (c) 2018-2023 Simons Foundation
// Copyright (c) 2017 Hugo U.R. Strand
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You may obtain a copy of the License at
//     https://www.gnu.org/licenses/gpl-3.0.txt
//
// Authors: Michel Ferrero, Henri Menke, Olivier Parcollet, Priyanka Seth, Hugo U. R. Strand, Nils Wentzell, Thomas Ayral

/**
 * @file
 * @brief Implementation details for triqs/mc_tools/mc_generic.hpp.
 */

#include "./concepts.hpp"
#include "./mc_generic.hpp"
#include "../stat/log_binning.hpp"
#include "../utility/signal_handler.hpp"
#include "../utility/timestamp.hpp"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <mpi/mpi.hpp>
#include <mpi/monitor.hpp>
#include <mpi/vector.hpp>
#include <nda/macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tuple>

namespace triqs::mc_tools {

  template <DoubleOrComplex MCSignType> int mc_generic<MCSignType>::run(run_param_t const &params) {
    EXPECTS(params.cycle_length > 0);
    EXPECTS(params.stop_callback);
    EXPECTS(params.after_cycle_duty);
    cycle_length_.length = params.cycle_length;

    // set the initial sign if specified
    if (params.initial_sign != default_initial_sign) sign_ = params.initial_sign;

    // reset move statistics, measure count and phase timer (accumulate_auto_cycle continues them); time the moves only
    // where their durations are reported
    auto &phase_timer = params.phase == mc_phase::warmup ? warmup_timer_ : acc_timer_;
    if (not resume_counters_) {
      moves_.clear_statistics();
      nmeasures_done_ = 0;
      phase_timer.reset();
    }
    moves_.set_timed(verbosity_lvl_ >= 4);

    // start timers
    run_timer_ = {};
    run_timer_.start();
    phase_timer.start();

    // start signal handler
    triqs::signal_handler::start();

    // start MPI monitors
    std::unique_ptr<mpi::monitor> exception_monitor;
    if (params.propagate_exception and mpi::has_env) exception_monitor = std::make_unique<mpi::monitor>(params.comm);
    std::unique_ptr<mpi::monitor> cycle_monitor;
    if (params.continue_after_ncycles_done and mpi::has_env) cycle_monitor = std::make_unique<mpi::monitor>(params.comm);

    // prepare the simulation parameters and statistics
    auto const rank            = params.comm.rank();
    bool stop_flag             = params.ncycles == 0;
    std::int64_t cycle_counter = 1;
    double next_print_info     = 0.1;
    double next_check_except   = params.check_exception_interval;
    double next_check_cycles   = params.check_cycles_interval;
    percentage_done_           = stop_flag ? 100 : 0;

    // run simulation
    for (; !stop_flag; ++cycle_counter) {
      try {
        // do cycle_length MC steps / cycle
        auto const t0 = split_timing_ ? clock::now() : clock::time_point{};
        for (std::int64_t i = 0; i < params.cycle_length; ++i) {
          if (triqs::signal_handler::received()) throw triqs::signal_handler::exception{};
          // Metropolis step
          metropolis_step();
          ++config_id_;
        }
        auto const t1 = split_timing_ ? clock::now() : clock::time_point{};
        // skip after-cycle duties in overtime cycles: they may communicate and have to run
        // exactly ncycles times on every rank (see run_param_t::continue_after_ncycles_done)
        bool const in_overtime = params.ncycles > 0 and cycle_counter > params.ncycles;
        if (not in_overtime) after_cycle_duties(params);
        if (params.enable_measures) do_measurements();
        if (split_timing_) {
          split_.moves += std::chrono::duration<double>(t1 - t0).count();
          split_.rest += std::chrono::duration<double>(clock::now() - t1).count();
          split_.n_moves += params.cycle_length;
          ++split_.n_cycles;
        }
      } catch (triqs::signal_handler::exception const &) {
        // current cycle is interrupted, simulation is stopped below
        std::cerr << fmt::format("[Rank {}] Signal caught in mc_generic::run: Stopping the simulation.\n", rank);
      } catch (std::exception const &err) {
        // log the exception and node number, either abort or report to other nodes
        std::cerr << fmt::format("[Rank {}] Error int mc_generic::run: Exception occured:\n{}\n", rank, err.what());
        if (exception_monitor) {
          exception_monitor->report_local_event();
          break;
        } else {
          params.comm.abort(2);
        }
      }

      // recompute fraction done and runtime so far
      percentage_done_ = static_cast<double>(cycle_counter) * 100.0 / params.ncycles;
      double runtime   = run_timer_;

      // is it time to print simulation info
      if (runtime > next_print_info) {
        // increase time interval non-linearly until next print and print info
        next_print_info = 1.25 * runtime + 2.0;
        print_sim_info(params, cycle_counter);
      }

      // is it time to check for exceptions on other ranks
      if (exception_monitor && runtime > next_check_except) {
        // increase time until next check and check other ranks
        next_check_except += params.check_exception_interval;
        stop_flag |= exception_monitor->event_on_any_rank();
      }

      // have we done all requested cycles
      if (percentage_done_ >= 100) {
        if (cycle_monitor) {
          // if continue_after_ncycles_done == true, report to other ranks
          cycle_monitor->report_local_event();
          // is it time to check if the other ranks are finished as well
          if (runtime > next_check_cycles) {
            // increase time until next check and check other ranks
            next_check_cycles += params.check_cycles_interval;
            stop_flag |= cycle_monitor->event_on_all_ranks();
          }
        } else {
          // if continue_after_ncycles_done == false, stop the simulation
          stop_flag = true;
        }
      }

      // update stop flag
      stop_flag |= (params.stop_callback() || triqs::signal_handler::received());
    }

    // stop timers
    run_timer_.stop();
    phase_timer.stop();

    // update statistics
    --cycle_counter;
    ncycles_done_ += cycle_counter;

    // print final simulation info
    print_sim_info(params, cycle_counter);

    // stop signal handler
    int status = (percentage_done_ >= 100 ? 0 : (triqs::signal_handler::received() ? 2 : 1));
    triqs::signal_handler::stop();

    // stop MPI monitors
    if (exception_monitor) {
      exception_monitor->finalize_communications();
      if (exception_monitor->event_on_any_rank())
        throw std::runtime_error(fmt::format("[Rank {}] MC simulation stopped because an exception occurred on one of the MPI ranks", rank));
    }
    if (cycle_monitor) {
      // a rank stopped early (stop_callback, signal) is done too: else the ranks in overtime wait for it until their own stop
      cycle_monitor->report_local_event();
      cycle_monitor->finalize_communications();
    }

    // final reports
    if (status == 1) report_ << fmt::format("[Rank {}] MC simulation stopped because stop_callback() returned true\n", rank);
    if (status == 2) report_ << fmt::format("[Rank {}] MC simulation stopped because a signal has been received\n", rank);

    return status;
  }

  template <DoubleOrComplex MCSignType> int mc_generic<MCSignType>::warmup(run_param_t const &params) {
    report_(3) << fmt::format("[Rank {}] Performing warmup phase...\n", params.comm.rank());
    auto p            = params;
    p.enable_measures = false;
    p.phase           = mc_phase::warmup;
    return run(p);
  }

  template <DoubleOrComplex MCSignType> int mc_generic<MCSignType>::accumulate(run_param_t const &params) {
    report_(3) << fmt::format("[Rank {}] Performing accumulation phase...\n", params.comm.rank());
    auto p               = params;
    p.enable_measures    = true;
    p.enable_calibration = false;
    p.phase              = mc_phase::accumulation;
    return run(p);
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::measure_autocorrelation(run_param_t const &params, std::function<void(std::vector<double> &)> observables) {
    std::vector<double> x;
    std::vector<stat::log_binning<double>> series;
    bool long_enough = false, ended = false;
    // the series are pooled, so every rank's ends with the first one's: a rank with slow moves held the others in
    // overtime until max_time (SMnO d, 12-17: rank 0 did its 5e6 moves in 3 min, then waited 2 h)
    std::unique_ptr<mpi::monitor> done;
    if (mpi::has_env) done = std::make_unique<mpi::monitor>(params.comm);
    std::int64_t calls = 0;
    auto p             = params;
    p.cycle_length     = 1;
    p.after_cycle_duty = [&, duty = params.after_cycle_duty] {
      duty();
      observables(x);
      if (series.empty()) series.assign(x.size(), stat::log_binning<double>{0.0, -1});
      for (std::size_t i = 0; i < x.size(); ++i) series[i] << x[i];
      // this rank's series ends at the first power of two n >= 1024 with n >= 200 x its own tau, or at ncycles
      long const n = series.empty() ? 0 : series[0].count();
      if (done and params.ncycles > 0 and n >= params.ncycles) done->report_local_event();
      if (n >= 1024 and (n & (n - 1)) == 0) {
        double t_int = 0;
        for (auto const &s : series) {
          auto [mean, errs, taus, effs] = s.mean_errors_and_taus(64);
          if (not taus.empty() and std::isfinite(taus.back())) t_int = std::max(t_int, taus.back());
        }
        double const t = t_int > 0 ? 0.5 / std::atanh(1 / (1 + 2 * t_int)) : 0.0;
        long_enough    = t > 0 and double(n) >= 200 * t;
        if (done and long_enough) done->report_local_event();
      }
    };
    p.stop_callback = [&, stop = params.stop_callback] {
      if (done and ++calls % 64 == 0) ended = done->event_on_any_rank();
      return long_enough or ended or stop();
    };
    int status = warmup(p);
    if ((long_enough or ended) and status == 1) status = 0; // ended by a series' length, not by the caller's stop_callback
    if (done) done->finalize_communications();

    double tau_int = 0;
    bool resolved  = !series.empty();
    for (auto const &s : series) {
      auto [mean, errs, taus, effs] = s.mean_errors_and_taus(params.comm, 64);
      if (taus.empty()) resolved = false;
      else if (std::isfinite(taus.back()))
        tau_int = std::max(tau_int, taus.back());
    }
    cycle_length_.tau          = resolved && tau_int > 0 ? 0.5 / std::atanh(1 / (1 + 2 * tau_int)) : 0.0;
    cycle_length_.tau_resolved = resolved;
    return status;
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::accumulate_auto_cycle(run_param_t const &params, std::int64_t max_length) {
    EXPECTS(params.ncycles >= 0 and max_length > 0);
    struct resume_guard {
      bool &on;
      ~resume_guard() { on = false; }
    } guard{resume_counters_};

    auto stretch = [&](std::int64_t n, std::int64_t L) {
      auto p           = params;
      p.ncycles        = n;
      p.cycle_length   = L;
      int const status = accumulate(p);
      resume_counters_ = true;
      return std::pair{status, mpi::all_reduce(int(status == 0), params.comm, MPI_MIN) == 1};
    };

    double const tau         = cycle_length_.tau;
    std::int64_t const L1    = std::clamp<std::int64_t>(std::llround(tau), 1, max_length);
    std::int64_t const n_cal = std::clamp<std::int64_t>(params.ncycles / 20, 2, 100);
    cycle_length_.measure_moves = 0;
    if (params.ncycles < n_cal) return stretch(params.ncycles, L1).first;

    // the calibration: the moves and the rest of each cycle (measurements, after-cycle duty) timed apart, summed over ranks
    split_         = {};
    split_timing_  = true;
    auto [status, go] = stretch(n_cal, L1);
    split_timing_  = false;
    if (not go) return status;
    double const t_moves = mpi::all_reduce(split_.moves, params.comm), t_rest = mpi::all_reduce(split_.rest, params.comm);
    double const n_moves = mpi::all_reduce(double(split_.n_moves), params.comm), n_cyc = mpi::all_reduce(double(split_.n_cycles), params.comm);
    if (t_moves > 0 and n_cyc > 0) {
      double const m = (t_rest / n_cyc) / (t_moves / n_moves);
      std::int64_t best;
      if (tau > 0) {
        auto cost = [tau, m](std::int64_t L) { return (L + m) / std::tanh(L / (2 * tau)); };
        best      = 1;
        for (std::int64_t L = 2, L_max = std::min<std::int64_t>(max_length, std::llround(10 * (tau + m)) + 1); L <= L_max; ++L)
          if (cost(L) < cost(best)) best = L;
      } else { // tau unresolved: the measurements at a tenth of the time
        best = std::clamp<std::int64_t>(std::llround(std::ceil(9 * m)), 1, max_length);
      }
      cycle_length_.length        = best;
      cycle_length_.measure_moves = m;
    }
    if (params.ncycles > n_cal) status = stretch(params.ncycles - n_cal, cycle_length_.length).first;
    return status;
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::run(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, bool enable_measures,
                                  mpi::communicator c, bool enable_calibration) {
    return run({.ncycles            = ncycles,
                .cycle_length       = cycle_length,
                .stop_callback      = stop_callback,
                .comm               = c,
                .enable_measures    = enable_measures,
                .enable_calibration = enable_calibration,
                .phase              = enable_measures ? mc_phase::accumulation : mc_phase::warmup});
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::warmup(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, MCSignType initial_sign,
                                     mpi::communicator c) {
    return warmup({.ncycles = ncycles, .cycle_length = cycle_length, .stop_callback = stop_callback, .initial_sign = initial_sign, .comm = c});
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::warmup(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, mpi::communicator c) {
    return warmup({.ncycles = ncycles, .cycle_length = cycle_length, .stop_callback = stop_callback, .comm = c});
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::accumulate(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, mpi::communicator c) {
    return accumulate({.ncycles = ncycles, .cycle_length = cycle_length, .stop_callback = stop_callback, .comm = c});
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::warmup_and_accumulate(std::int64_t ncycles_warmup, std::int64_t ncycles_acc, std::int64_t cycle_length,
                                                    std::function<bool()> stop_callback, MCSignType initial_sign, mpi::communicator c) {
    auto status =
       warmup({.ncycles = ncycles_warmup, .cycle_length = cycle_length, .stop_callback = stop_callback, .initial_sign = initial_sign, .comm = c});
    if (status == 0) status = accumulate({.ncycles = ncycles_acc, .cycle_length = cycle_length, .stop_callback = stop_callback, .comm = c});
    return status;
  }

  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::warmup_and_accumulate(std::int64_t ncycles_warmup, std::int64_t ncycles_acc, std::int64_t cycle_length,
                                                    std::function<bool()> stop_callback, mpi::communicator c) {
    return warmup_and_accumulate(ncycles_warmup, ncycles_acc, cycle_length, stop_callback, default_initial_sign, c);
  }

  template <DoubleOrComplex MCSignType> void mc_generic<MCSignType>::collect_results(mpi::communicator const &c) {
    report_(3) << fmt::format("[Rank {}] Collect results: Waiting for all MPI processes to finish accumulating...\n", c.rank());

    // collect results from all MPI processes
    measures_.collect_results(c);
    moves_.collect_statistics(c);
    auto tot_nmeasures = mpi::reduce(nmeasures_done_, c);
    auto tot_duration  = mpi::reduce(get_accumulation_time(), c);

    // generate rank dependent output string (skipped on ranks where it would not be printed;
    // gather below is still called on every rank with an empty contribution to keep the collective safe)
    std::string info;
    if (verbosity_lvl_ >= 3) {
      info = "\n";
      info += fmt::format("[Rank {}] Warmup duration: {:.4f} seconds [{}]\n", c.rank(), get_warmup_time(), get_warmup_time_HHMMSS());
      info += fmt::format("[Rank {}] Simulation duration: {:.4f} seconds [{}]\n", c.rank(), get_accumulation_time(), get_accumulation_time_HHMMSS());
      info += fmt::format("[Rank {}] Number of measures: {}\n", c.rank(), nmeasures_done_);
      info += fmt::format("[Rank {}] Cycles (measures) / second: {:.2e}\n", c.rank(), nmeasures_done_ / get_accumulation_time());
      info += fmt::format("[Rank {}] Measurement durations (total = {:.4f}):\n{}", c.rank(), measures_.total_duration(),
                          measures_.get_timings(fmt::format("[Rank {}]   ", c.rank())));
      if (verbosity_lvl_ >= 4)
        info += fmt::format("[Rank {}] Move durations (total = {:.4f}):\n{}", c.rank(), moves_.total_duration(),
                            moves_.get_timings(fmt::format("[Rank {}]   ", c.rank())));
      info += fmt::format("[Rank {}] Move statistics:\n{}", c.rank(), moves_.get_statistics(fmt::format("[Rank {}]   ", c.rank())));
    }

    // gather all output strings on rank 0 to print in order (collective; ranks with low verbosity contribute "")
    auto all_infos = mpi::gather(info, c);
    if (c.rank() == 0) {
      report_(3) << all_infos;
      std::string more_info{"\n"};
      more_info += fmt::format("Total number of measures: {}\n", tot_nmeasures);
      more_info += fmt::format("Total cycles (measures) / second: {:.2e}\n", tot_nmeasures / tot_duration);
      report_(2) << more_info;
    }
  }

  template <DoubleOrComplex MCSignType> void mc_generic<MCSignType>::print_sim_info(run_param_t const &params, std::int64_t cycle_counter) {
    // current simulation parameters
    auto const rank           = params.comm.rank();
    double const runtime      = run_timer_;
    auto const cycles_per_sec = static_cast<double>(cycle_counter) / runtime;

    // do the printing
    if (percentage_done_ < 0) {
      report_(3) << fmt::format("[Rank {}] {} cycle {}, {:.2e} cycles/sec\n", rank, utility::timestamp(), cycle_counter, cycles_per_sec);
    } else {
      report_(3) << fmt::format("[Rank {}] {} {:>6.2f}% done, ETA {}, cycle {} of {}, {:.2e} cycles/sec\n", rank, utility::timestamp(),
                                percentage_done_, utility::estimate_time_left(params.ncycles, cycle_counter, run_timer_), cycle_counter,
                                params.ncycles, cycles_per_sec);
    }
    if (params.enable_measures) report_(3) << measures_.report();
  }

  template <DoubleOrComplex MCSignType> void mc_generic<MCSignType>::metropolis_step() {
    double r = moves_.attempt();
    if (rng_() < std::min(1.0, r)) {
      sign_ *= moves_.accept();
    } else {
      moves_.reject();
    }
  }

  template <DoubleOrComplex MCSignType> void mc_generic<MCSignType>::after_cycle_duties(run_param_t const &params) {
    params.after_cycle_duty();
    if (params.enable_calibration) moves_.calibrate(params.comm);
  }

  template <DoubleOrComplex MCSignType> void mc_generic<MCSignType>::do_measurements() {
    ++nmeasures_done_;
    for (auto &m : measures_aux_) m();
    measures_.accumulate(sign_);
  }

  // Explicit template instantiations.
  template <DoubleOrComplex MCSignType>
  int mc_generic<MCSignType>::warmup_auto(run_param_t const &params, std::function<double()> order, std::function<MCSignType()> reweighting) {
    EXPECTS(params.ncycles > 0);
    struct guards {
      mc_generic &mc;
      int verbosity;
      ~guards() {
        mc.resume_counters_ = false;
        mc.set_verbosity(verbosity);
      }
    } guard{*this, verbosity_lvl_};
    auto report = utility::report_stream(&std::cout, params.comm.rank() == 0 ? verbosity_lvl_ : 0);
    set_verbosity(0); // the stages print nothing: the lines below

    // the order after every cycle; mean and squared standard error of series[a, b), autocorrelation included (log binning;
    // a window too short for an error gets 0, and a drift then fails the test)
    std::vector<double> series;
    MCSignType sign_sum = 0;
    double weight_sum   = 0;
    auto p              = params;
    p.after_cycle_duty  = [&, duty = params.after_cycle_duty] {
      duty();
      series.push_back(order());
      MCSignType const r = reweighting ? reweighting() : MCSignType(1);
      sign_sum += sign_ * r;
      weight_sum += std::abs(r);
    };
    auto window = [&](std::size_t a, std::size_t b) {
      stat::log_binning<double> lb{0.0, -1};
      for (auto i = a; i < b; ++i) lb << series[i];
      auto [mean, errs, taus, effs] = lb.mean_errors_and_taus(16);
      double const err              = errs.empty() ? 0.0 : errs.back();
      return std::pair{mean, err * err};
    };

    // doubling stages of 100, 200, 400, ... cycles; after the stage ending at n cycles, the drift of the order between the
    // quarters [n/2, 3n/4) and [3n/4, n), averaged over the ranks (independent chains), against the larger of two standard
    // errors and 1 % of the mean order (a relative floor, as cthyb/ctseg/ctint upstream's 3 %: a stationary order passes it
    // whatever its noise estimate)
    constexpr std::int64_t first_stage = 100;
    int passed_in_a_row                = 0;
    std::int64_t n                     = 0;
    while (n < params.ncycles) {
      p.ncycles        = std::min(std::max(n, first_stage), params.ncycles - n);
      int const st     = warmup(p);
      resume_counters_ = true;
      p.initial_sign   = default_initial_sign; // the first stage sets it
      n                = std::int64_t(series.size());
      if (int const status = mpi::all_reduce(st, params.comm, MPI_MAX); status != 0) {
        if (status == 1) report << fmt::format("Warning: the warmup was cut by its stop_callback after {} cycles, before the order settled\n", n);
        return status;
      }

      auto const [mA, vA] = window(n / 2, 3 * n / 4);
      auto const [mB, vB] = window(3 * n / 4, n);
      double const ranks  = params.comm.size();
      double const d      = mB - mA;
      double const drift  = mpi::all_reduce(d, params.comm) / ranks;
      // the larger of the binning's error (right only for windows many autocorrelation times long) and the spread of the
      // ranks' drifts (independent chains: right for any autocorrelation; LNO dimer 7756594 failed to settle without it)
      double var = mpi::all_reduce(vA + vB, params.comm) / (ranks * ranks);
      if (ranks > 1) var = std::max(var, (mpi::all_reduce(d * d, params.comm) - ranks * drift * drift) / (ranks * (ranks - 1)));
      double const sigma = std::sqrt(var);
      double const mean   = mpi::all_reduce(mB, params.comm) / ranks;
      passed_in_a_row     = std::abs(drift) <= std::max(2 * sigma, 0.01 * std::abs(mean)) ? passed_in_a_row + 1 : 0;
      report(3) << fmt::format("  {} cycles: mean order {:.4g}, drift {:.3g} +- {:.2g}, sign {:.4g}{}\n", n, mean, drift, sigma,
                               std::real(sign_sum) / weight_sum, passed_in_a_row >= 2 ? ": settled" : "");
      if (passed_in_a_row >= 2) return 0;
    }
    report << fmt::format("Warning: the perturbation order has not settled after {} warmup cycles\n", n);
    return 0;
  }

  template class mc_generic<double>;
  template class mc_generic<std::complex<double>>;

} // namespace triqs::mc_tools

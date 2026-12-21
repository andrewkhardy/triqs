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
 * @brief Provides a generic class to run Monte Carlo simulations.
 */

#pragma once

#include "./concepts.hpp"
#include "./mc_measure_aux_set.hpp"
#include "./mc_measure_set.hpp"
#include "./mc_move_set.hpp"
#include "./random_generator.hpp"
#include "../utility/report_stream.hpp"
#include "../utility/timer.hpp"
#include "../utility/timestamp.hpp"

#include <h5/h5.hpp>

#include <cstdint>
#include <chrono>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace triqs::mc_tools {

  /**
   * @brief Phase of a Monte Carlo simulation.
   *
   * @details Determines whether the elapsed time of a run() is attributed to the warmup or the accumulation timer.
   * This is deliberately decoupled from run_param_t::enable_measures so that a warmup phase can still take
   * measurements (e.g. to report running averages) while remaining timed as warmup.
   */
  enum class mc_phase { warmup, accumulation };

  /**
   * @ingroup triqs-mc-simulation
   * @brief Generic Monte Carlo class.
   *
   * @details This class provides a generic Monte Carlo simulation framework. It allows to register MC moves and
   * measures that fulfill the triqs::mc_tools::MCMove and triqs::mc_tools::MCMeasure concepts, respectively.
   * Additionally, one can register auxiliary measures that are callable objects (see triqs::mc_tools::measure_aux).
   *
   * Most MC simulations consist of two phases:
   * - **warmup phase**: No measurements are done during this phase. It is used to equilibrate the underlying Markov 
   * chain and to optionally calibrate the MC moves.
   * - **accumulation phase**: This phase is used to accumulate measurements. The Markov chain is assumed to be already
   * warmed up such that it generates MC configurations distrubuted according to the desired probability distribution.
   *
   * Both phases follow the same overall procedure:
   * ```
   * while not stop_flag do
   *   for i in 1..cycle_length do
   *     perform a Metropolis accept/reject step to update MC configuration;
   *   end
   *   perform after-cycle duties, e.g. measurements, calibration, etc.;
   *   update stop_flag;
   * end
   * ```
   *
   * As you can see, a cycle consists of `cycle_length` MC steps each of which does a single Metropolis accept/reject
   * step. The after-cycle duties depend on the phase of the simulation and on input parameters. For example, in the
   * accumulation phase, measurements are performed after each cycle, while in the warmup phase, moves might be
   * calibrated to optimize the sampling procedure.
   *
   * The simulation stops when one of the following conditions is met:
   * - The number of requested cycles is done (if the number is \f$ < 1 \f$, the simulation runs indefinitely).
   * - A user provided callback function returns true.
   * - A signal is caught by the signal handler provided in triqs/utility/signal_handler.hpp.
   * - An exception is caught.
   *
   * @tparam MCSignType Type of the sign/weight of a MC configuration (triqs::mc_tools::DoubleOrComplex).
   */
  template <DoubleOrComplex MCSignType> class mc_generic {
    private:
    // Value to indicate that the initial sign of the user-provided parameters should not be used.
    static constexpr MCSignType default_initial_sign = std::numeric_limits<double>::infinity();

    public:
    /// User-provided MC simulation parameters for the run() method.
    struct run_param_t {
      /// Number of MC cycles to run (< 1 to run indefinitely).
      std::int64_t ncycles = -1;

      /// Number of MC steps/moves per cycle.
      std::int64_t cycle_length = 1;

      /**
       * @brief Optional callback function that returns a boolean value indicating if we should stop the simulation.
       * Executed at the end of each cycle.
       */
      std::function<bool()> stop_callback = []() { return false; };

      /**
       * @brief The sign of the MC weight is initialized to this value before the simulation starts (if it is `!=
       * default_initial_sign`).
       */
      MCSignType initial_sign = default_initial_sign;

      /// MPI communicator.
      mpi::communicator comm = mpi::communicator{};

      /**
       * @brief Callback function that is executed after each of the first `ncycles` cycles.
       *
       * @details Not executed during overtime cycles (see continue_after_ncycles_done), so it runs exactly
       * `ncycles` times on every rank and may therefore safely contain MPI communication.
       */
      std::function<void()> after_cycle_duty = []() {};

      /// Should we propagate exceptions to all MPI ranks or abort the simulation immediately?
      bool propagate_exception = true;

      /// Should we take measurements during the simulation? Usually false during the warmup phase.
      bool enable_measures = true;

      /// Should we calibrate the moves during the simulation? Usually false during the accumulation phase.
      bool enable_calibration = false;

      /// Simulation phase, selecting whether the elapsed time is recorded as warmup or accumulation time.
      /// Decoupled from enable_measures so that a measuring run() can still be timed as warmup.
      mc_phase phase = mc_phase::accumulation;

      /**
       * @brief Should we continue the simulation on the current rank after the given number of cycles is done and wait
       * for all other ranks to finish as well or should we stop immediately?
       *
       * @details Defaults to true so that ranks which finish early keep doing useful work (e.g. accumulating
       * measurements) instead of idling at the collect_results barrier. Only has an effect under an MPI environment
       * (see mpi::has_env); set to false to recover the legacy behavior of stopping exactly at `ncycles`.
       *
       * Overtime cycles perform moves and measurements only: `after_cycle_duty` and move calibration stop after
       * `ncycles`, so per-cycle MPI communication (e.g. a collective move calibrate) stays in lockstep across
       * ranks and cannot deadlock on the rank-dependent number of overtime cycles.
       */
      bool continue_after_ncycles_done = true;

      /// Time interval (in seconds) after which the simulation checks for exceptions on other nodes.
      double check_exception_interval = 0.01;

      /**
       * @brief Time interval (in seconds) after which the simulation checks if all other nodes have finished their cycles.
       *
       * @details The ranks learn that all are done through a non-blocking broadcast that advances only when a rank
       * checks, so every level of the broadcast tree can add one interval: at 1 s that was about 5-8 s per phase on 128
       * ranks, idle in a warmup or autocorrelation series (11-28: 8-9 s of a one-minute CT-SEG solve). A check is one
       * MPI_Test.
       */
      double check_cycles_interval = 0.01;
    };

    /// Cycle length chosen at run time (see measure_autocorrelation() and accumulate_auto_cycle()).
    struct cycle_length_t {
      /// Moves per cycle of the current (or last) run: set by every run, chosen by accumulate_auto_cycle(). A measure that
      /// keeps a pointer to it sees the cycle length in use.
      std::int64_t length = 0;

      /// Exponential autocorrelation time of the observables in moves, from the last measure_autocorrelation().
      double tau = 0;

      /// Did that series hold the 64 samples (summed over the ranks) a log binning needs to give tau? If not, tau = 0.
      bool tau_resolved = false;

      /// Fixed time of a cycle (its measurements and after-cycle duty) in units of the time of one move.
      double measure_moves = 0;
    };

    /**
     * @brief Construct a generic Monte Carlo class.
     *
     * @param rng_name Name of the RNG to be used (see triqs::mc_tools::random_generator).
     * @param rng_seed Seed for the RNG.
     * @param verbosity_lvl Verbosity level (see triqs::utility::report_stream).
     */
    mc_generic(const std::string &rng_name, std::uint64_t rng_seed, int verbosity_lvl)
       : rng_(rng_name, rng_seed, mpi::communicator{}), moves_(rng_), report_(&std::cout, verbosity_lvl), verbosity_lvl_(verbosity_lvl) {}

    /**
     * @brief Construct a generic Monte Carlo class with an independent RNG stream on each MPI rank.
     *
     * @details All ranks should pass the same seed; the rank identifies the stream
     * (see triqs::mc_tools::random_generator).
     *
     * @param rng_name Name of the RNG to be used (see triqs::mc_tools::random_generator).
     * @param rng_seed Seed for the RNG, shared by all ranks.
     * @param c MPI communicator whose rank identifies the RNG stream.
     * @param verbosity_lvl Verbosity level (see triqs::utility::report_stream).
     */
    mc_generic(const std::string &rng_name, std::uint64_t rng_seed, mpi::communicator c, int verbosity_lvl)
       : rng_(rng_name, rng_seed, c), moves_(rng_), report_(&std::cout, verbosity_lvl), verbosity_lvl_(verbosity_lvl) {}

    /// Set the verbosity level.
    void set_verbosity(int v) {
      verbosity_lvl_ = v;
      report_        = utility::report_stream(&std::cout, v);
    }

    /// Get the current sign of the MC configuration.
    [[nodiscard]] MCSignType get_sign() const { return sign_; }

    /**
     * @brief Register a new MC move.
     *
     * @tparam T triqs::mc_tools::MCMove type.
     * @param m MC move to register.
     * @param name Name of the move.
     * @param weight Weight of the move which is proportional to its proposal probability (\f$ \geq 0 \f$).
     */
    template <typename T> void add_move(T &&m, std::string name, double weight = 1.0) { moves_.add(std::forward<T>(m), name, weight); }

    /**
     * @brief Register a new MC measure.
     *
     * @tparam T triqs::mc_tools::MCMeasure type.
     * @param m MC measure to register.
     * @param name Name of the measure.
     * @param enable_timer Enable the timer in the measure::accumulate and measure::collect_results methods.
     * @param enable_report Enable the measure::report method.
     * @return Iterator to the registered measure.
     */
    template <typename T> auto add_measure(T &&m, std::string name, bool enable_timer = true, bool enable_report = false) {
      return measures_.insert(std::forward<T>(m), name, enable_timer, enable_report);
    }

    /**
     * @brief Register a new auxiliary MC measure.
     *
     * @tparam T Type of the auxiliary measure.
     * @param m_ptr Shared pointer to the auxiliary MC measure to register.
     */
    template <typename T> void add_measure_aux(std::shared_ptr<T> const &m_ptr) { measures_aux_.emplace_back(m_ptr); }

    /**
     * @brief Remove a registered MC measure.
     * @param it Iterator to the measure to remove.
     */
    void rm_measure(typename measure_set<MCSignType>::measure_itr_t const &it) { measures_.remove(it); }

    /// Remove all registered measures.
    void clear_measures() { measures_.clear(); }

    /**
     * @brief Run a generic MC simulation.
     *
     * @param params User-provided MC simulation parameters (see run_param_t).
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int run(run_param_t const &params);

    /**
     * @brief Run the warumup phase of the MC simulation.
     *
     * @details Measurements are always disabled, even if the `enable_measures` parameter is set to true.
     *
     * @param params User-provided MC simulation parameters (see run_param_t).
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int warmup(run_param_t const &params);

    /**
     * @brief Run the accumulations phase of the MC simulation.
     *
     * @details Measurements are always enabled and calibration is always disabled, even if the corresponding parameters
     * are set to true.
     *
     * @param params User-provided MC simulation parameters (see run_param_t).
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int accumulate(run_param_t const &params);

    /**
     * @brief Warmup in cycles of one move that measures the autocorrelation time of some observables.
     *
     * @details Runs `params.ncycles` cycles of one move without measurements (`params.cycle_length` is ignored) and,
     * after each and after `params.after_cycle_duty`, lets `observables` fill a vector with the current values (the same
     * number on every rank). tau is the largest exponential decay time over the components, in moves, from a log
     * binning of every rank's series, 1 + 2 tau_int = coth(1 / (2 tau)); a component without fluctuations is skipped.
     * It goes to get_cycle_length() for accumulate_auto_cycle(). Fewer than 64 samples summed over the ranks give tau = 0 and
     * tau_resolved = false. The series should be many tau long: the estimate is that of the longest bins.
     * Each rank ends its series at the first power of two n >= 1024 with n >= 200 x its own tau (the same estimate on its
     * series alone), `params.ncycles` at most: a fixed series long enough for the slowest models costs hours where a move
     * is slow (CT-INT at order ~1000). The first rank to end its series ends every rank's.
     *
     * @param params User-provided MC simulation parameters (see run_param_t).
     * @param observables Fills its argument with the observables of the current configuration.
     * @return As warmup().
     */
    int measure_autocorrelation(run_param_t const &params, std::function<void(std::vector<double> &)> observables);

    /**
     * @brief Warmup until the perturbation order has settled.
     *
     * @details Runs warmup cycles of `params.cycle_length` moves in doubling stages of 100, 200, 400, ... cycles and
     * records `order()` after every cycle (and after `params.after_cycle_duty`). After the stage ending at n cycles, the
     * first half is taken as the transient: the drift of the mean order from the quarter [n/2, 3n/4) to [3n/4, n),
     * averaged over the ranks (independent chains), is compared with its standard error: the larger of a log binning of
     * each window pooled over the ranks and the spread of the ranks' drifts, which holds for any autocorrelation time
     * (the binning underestimates the error when the windows are not many autocorrelation times long). A drift within
     * two standard errors, or within 1 % of the mean order (a floor that a stationary order passes whatever its noise
     * estimate), at two stages in a row ends the warmup, at most twice as long as needed. The ranks agree between the
     * stages, never inside a callback. It also ends after `params.ncycles` cycles or when `params.stop_callback` returns
     * true on any rank, with a warning that the order has not settled; neither is an error, and the caller goes on.
     *
     * @param params User-provided MC simulation parameters (see run_param_t); `ncycles` is the most cycles.
     * @param order The perturbation order of the current configuration.
     * @param reweighting The factor the measures multiply the sign by, for a weight sampled by its modulus (CT-HYB's
     * atomic_reweighting); none: 1. The sign printed is sum(sign * reweighting) / sum |reweighting|, the average sign the
     * measures report, not the product of the move signs alone.
     * @return As warmup(), the same on every rank.
     */
    int warmup_auto(run_param_t const &params, std::function<double()> order, std::function<MCSignType()> reweighting = {});

    /**
     * @brief Run the accumulation phase at the cycle length that minimises the time per independent measurement.
     *
     * @details A cycle of L moves takes t_fixed + L t_move. The first twentieth of `params.ncycles` (2 to 100 cycles: a run
     * stopped by time sets `params.ncycles` far above what it does)
     * runs at L1 = round(tau) with the moves and the rest of each cycle (measurements, after-cycle duty) timed apart and
     * summed over the ranks: m = t_fixed / t_move, measured directly (a difference of two cycle lengths' times is lost in
     * the timing noise when m << L1 and gave m = 0, hence L = 1, on half the seeds of long-tau models). The other cycles
     * run at the L in [1, max_length] that minimises (L + m) coth(L / (2 tau)), the same on every rank; without a tau,
     * at L = 9 m (measurements a tenth of the time). tau is that of the last measure_autocorrelation(). Every cycle is
     * measured; the measure count, accumulation time and move statistics cover all stretches. The choice is in
     * get_cycle_length().
     *
     * @param params User-provided MC simulation parameters (see run_param_t): `params.ncycles` >= 0, `params.cycle_length` is ignored.
     * @param max_length Largest cycle length to choose.
     * @return As accumulate().
     */
    int accumulate_auto_cycle(run_param_t const &params, std::int64_t max_length = 10'000'000);

    /// Get the cycle length chosen at run time and the numbers it was chosen from (see cycle_length_t).
    [[nodiscard]] cycle_length_t const &get_cycle_length() const { return cycle_length_; }

    /**
     * @brief Run a generic MC simulation.
     *
     * @param ncycles Number of MC cycles to run (\f$ < 1 \f$ to run indefinitely).
     * @param cycle_length Number of MC steps per cycle (\f$ > 0 \f$).
     * @param stop_callback Callback function to check if the simulation should be stopped (returns true to stop).
     * @param enable_measures Enable measurements at the end of each cycle (false during warmup phase).
     * @param c MPI communicator.
     * @param enable_calibration Enable calibration of the moves after each cycle (false during accumulation phase).
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int run(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, bool enable_measures,
            mpi::communicator c = mpi::communicator{}, bool enable_calibration = false);

    /**
     * @brief Run the warumup phase of the MC simulation.
     *
     * @param ncycles Number of warumup cycles to run (\f$ < 1 \f$ to run indefinitely).
     * @param cycle_length Number of MC steps per cycle (\f$ > 0 \f$).
     * @param stop_callback Callback function to check if the simulation should be stopped (returns true to stop).
     * @param initial_sign Sign of the initial MC configuration.
     * @param c MPI communicator.
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int warmup(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, MCSignType initial_sign,
               mpi::communicator c = mpi::communicator{});

    /// The same as warmup(std::int64_t, std::int64_t, std::function<bool()>, MCSignType, mpi::communicator) but without
    /// specifying the initial sign.
    int warmup(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, mpi::communicator c = mpi::communicator{});

    /**
     * @brief Run the accumulation phase of the MC simulation.
     *
     * @param ncycles Number of accumulation cycles to run (\f$ < 1 \f$ to run indefinitely).
     * @param cycle_length Number of MC steps per cycle (\f$ > 0 \f$).
     * @param stop_callback Callback function to check if the simulation should be stopped (returns true to stop).
     * @param c MPI communicator.
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int accumulate(std::int64_t ncycles, std::int64_t cycle_length, std::function<bool()> stop_callback, mpi::communicator c = mpi::communicator{});

    /**
     * @brief Run the warumup and accumulation phases of the MC simulation.
     *
     * @param ncycles_warmup Number of warumup cycles to run (\f$ < 1 \f$ to run indefinitely).
     * @param ncycles_acc Number of accumulation cycles to run (\f$ < 1 \f$ to run indefinitely).
     * @param cycle_length Number of MC steps per cycle (\f$ > 0 \f$).
     * @param stop_callback Callback function to check if the simulation should be stopped (returns true to stop).
     * @param initial_sign Sign of the initial MC configuration.
     * @param c MPI communicator.
     * @return 0 if the simulation has done all requested cycles, 1 if it has been stopped due to `stop_callback()`
     * returned true, 2 if it has been stopped due to a signal.
     */
    int warmup_and_accumulate(std::int64_t ncycles_warmup, std::int64_t ncycles_acc, std::int64_t cycle_length, std::function<bool()> stop_callback,
                              MCSignType initial_sign, mpi::communicator c = mpi::communicator{});

    /// The same as warmup_and_accumulate(std::int64_t, std::int64_t, std::int64_t, std::function<bool()>, MCSignType,
    /// mpi::communicator) but without specifying the initial sign.
    int warmup_and_accumulate(std::int64_t ncycles_warmup, std::int64_t ncycles_acc, std::int64_t cycle_length, std::function<bool()> stop_callback,
                              mpi::communicator c = mpi::communicator{});

    /**
     * @brief Collect results from multiple MPI processes.
     * @param c MPI communicator.
     */
    void collect_results(mpi::communicator const &c);

    /// Get the default run parameters.
    [[nodiscard]] auto get_run_params() const { return run_param_t{}; }

    /// Get the acceptance rates of all MC moves (see move_set::get_acceptance_rates).
    [[nodiscard]] std::map<std::string, double> get_acceptance_rates() const { return moves_.get_acceptance_rates(); }

    /// Get the percentage of the requested number of cycles done.
    [[nodiscard]] double get_percent() const { return percentage_done_; }

    /// Get a reference to the random number generator.
    random_generator &get_rng() { return rng_; }

    /// Get the number of cycles done.
    [[nodiscard]] int get_current_cycle_number() const { return ncycles_done_; }

    /// Get the ID of the current MC configuration.
    [[nodiscard]] int get_config_id() const { return config_id_; }

    /// Get the total time, i.e. the sum of the warmup and accumulation times, in seconds.
    [[nodiscard]] double get_duration() const { return get_total_time(); }

    /// Get the number of measurements done.
    [[nodiscard]] int get_nmeasures() const { return nmeasures_done_; }

    /// Get the total time, i.e. the sum of the warmup and accumulation times, in seconds.
    [[nodiscard]] double get_total_time() const { return get_warmup_time() + get_accumulation_time(); }

    /// Get the time spent in the warmup phase in seconds.
    [[nodiscard]] double get_warmup_time() const { return static_cast<double>(warmup_timer_); }

    /// Get the time spent in the warmup phase in hours, minutes, and seconds.
    [[nodiscard]] auto get_warmup_time_HHMMSS() const { return hours_minutes_seconds_from_seconds(warmup_timer_); }

    /// Get the time spent in the accumulation phase in seconds.
    [[nodiscard]] double get_accumulation_time() const { return static_cast<double>(acc_timer_); }

    /// Get the time spent in the accumulation phase in hours, minutes and seconds.
    [[nodiscard]] std::string get_accumulation_time_HHMMSS() const { return hours_minutes_seconds_from_seconds(acc_timer_); }

    /**
     * @brief Write the MC simulation object to HDF5.
     *
     * @details It writes the registered moves and measures as well as the number of cycles and measures that have been
     * done and the sign of the current configuration.
     *
     * @param g `h5::group` to be written to.
     * @param name Name of the subgroup.
     * @param mc MC simulation object to be written.
     */
    friend void h5_write(h5::group g, std::string const &name, mc_generic const &mc) {
      auto gr = g.create_group(name);
      h5_write(gr, "moves", mc.moves_);
      h5_write(gr, "measures", mc.measures_);
      h5_write(gr, "number_cycle_done", mc.ncycles_done_);
      h5_write(gr, "number_measure_done", mc.nmeasures_done_);
      h5_write(gr, "sign", mc.sign_);
    }

    /**
     * @brief Read the MC simulation object from HDF5.
     *
     * @details It reads the registered moves and measures as well as the number of cycles and measures that have been
     * done and the sign of the last configuration.
     *
     * @param g `h5::group` to be read from.
     * @param name Name of the subgroup.
     * @param mc MC simulation object to be read into.
     */
    friend void h5_read(h5::group g, std::string const &name, mc_generic &mc) {
      auto gr = g.open_group(name);
      h5_read(gr, "moves", mc.moves_);
      h5_read(gr, "measures", mc.measures_);
      h5_read(gr, "number_cycle_done", mc.ncycles_done_);
      h5_read(gr, "number_measure_done", mc.nmeasures_done_);
      h5_read(gr, "sign", mc.sign_);
    }

    private:
    // Print simulation info.
    void print_sim_info(run_param_t const &params, std::int64_t cycle_counter);

    // Do a single Metropolis accept/reject step.
    void metropolis_step();

    // Perform after-cycle duties: the user-provided duty and move calibration. Both may communicate,
    // so this must be called the same number of times on every rank (it is skipped in overtime cycles).
    void after_cycle_duties(run_param_t const &params);

    // Perform all measurements and update their counter.
    void do_measurements();

    private:
    random_generator rng_;
    move_set<MCSignType> moves_;
    measure_set<MCSignType> measures_;
    std::vector<measure_aux> measures_aux_;
    utility::report_stream report_;
    utility::timer run_timer_;
    utility::timer acc_timer_;
    utility::timer warmup_timer_;
    MCSignType sign_{1};
    std::int64_t nmeasures_done_{0};
    std::int64_t ncycles_done_{0};
    double percentage_done_{0};
    std::int64_t config_id_{0};
    int verbosity_lvl_{0};
    cycle_length_t cycle_length_;
    // run() continues the phase timer, measure count and move statistics instead of resetting them
    bool resume_counters_{false};
    // accumulate_auto_cycle's calibration: run() times the moves and the rest of each cycle apart
    using clock = std::chrono::steady_clock;
    bool split_timing_{false};
    struct {
      double moves = 0, rest = 0;
      std::int64_t n_moves = 0, n_cycles = 0;
    } split_;
  };

  // Explicit template instantiation declarations.
  extern template class mc_generic<double>;
  extern template class mc_generic<std::complex<double>>;

} // namespace triqs::mc_tools

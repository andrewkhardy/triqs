// Copyright (c) 2015-2018 Commissariat à l'énergie atomique et aux énergies alternatives (CEA)
// Copyright (c) 2015-2018 Centre national de la recherche scientifique (CNRS)
// Copyright (c) 2018 Simons Foundation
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
// Authors: Michel Ferrero, Olivier Parcollet, Nils Wentzell

#include <cstddef>
#include <triqs/mc_tools/mc_generic.hpp>
#include <triqs/test_tools/arrays.hpp>

#include <mpi/mpi.hpp>

#include <chrono>
#include <cstdint>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <thread>

// MC configuration for integrating a sin(x) using naive MC integration.
struct mc_config {
  double a{0};
  double b{std::numbers::pi};
  double x{0};
  [[nodiscard]] double eval() const { return std::sin(x); }
};

// Draw a new x from a uniform distribution.
struct move_x {
  using rng_type = triqs::mc_tools::random_generator;
  std::reference_wrapper<mc_config> config;
  std::reference_wrapper<rng_type> rng;
  double new_x{0};
  move_x(mc_config &config, rng_type &rng) : config(config), rng(rng) {}
  double attempt() {
    new_x = rng.get()(config.get().a, config.get().b);
    return 1.0;
  }
  double accept() {
    config.get().x = new_x;
    return 1.0;
  }
};

// Measure the integral.
struct integral_1d {
  static constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
  std::reference_wrapper<mc_config> config;
  double sum_fx{0.0};
  double sum_fx_sq{0.0};
  std::int64_t count{0};
  integral_1d(mc_config &config) : config(config) {}
  void accumulate(double) {
    auto fx = config.get().eval();
    sum_fx += fx;
    sum_fx_sq += fx * fx;
    ++count;
  }
  void collect_results(mpi::communicator c) {
    auto sum_fx_red    = mpi::reduce(sum_fx, c);
    auto sum_fx_sq_red = mpi::reduce(sum_fx_sq, c);
    auto count_red     = static_cast<double>(mpi::reduce(count, c));
    if (c.rank() == 0) {
      auto ba   = config.get().b - config.get().a;
      auto mean = nan;
      auto err  = nan;
      if (count_red > 0) {
        mean = sum_fx_red / count_red * ba;
        err  = 0.0;
        if (count_red > 1) {
          auto var = (sum_fx_sq_red - sum_fx_red / count_red) / (count_red - 1) * ba * ba;
          err      = std::sqrt(var / count_red);
        }
      }
      fmt::print("Integral =  {} +/-  {}\n", mean, err);
    }
  }
};

// Fixture for mc_generic tests.
class TRIQSMCTools : public ::testing::Test {
  protected:
  void SetUp() override {
    // add move
    mc.add_move(move_x{config, mc.get_rng()}, "move_x");

    // add measure
    mc.add_measure(integral_1d{config}, "integral_1d");
  }

  mpi::communicator comm{};
  // All ranks pass the same seed; the communicator-only random_generator derives a distinct
  // stream per rank (a rank-dependent seed now trips its "same seed on all ranks" check).
  triqs::mc_tools::mc_generic<double> mc{"mt19937_64", 0x12af5988ull, 3};
  mc_config config{};
};

// Test a basic MC simulation with specific parameters.
void test_mc_basic(triqs::mc_tools::mc_generic<double> &mc, std::int64_t ncycles, std::int64_t cycle_length) {
  auto params                        = mc.get_run_params();
  params.ncycles                     = ncycles;
  params.cycle_length                = cycle_length;
  params.continue_after_ncycles_done = false; // assert exact cycle counts
  EXPECT_EQ(mc.accumulate(params), 0);
  mc.collect_results(params.comm);
  EXPECT_DOUBLE_EQ(mc.get_percent(), 100);
  EXPECT_EQ(mc.get_current_cycle_number(), params.ncycles);
  EXPECT_EQ(mc.get_nmeasures(), ncycles);
  EXPECT_EQ(mc.get_config_id(), params.ncycles * params.cycle_length);
  if (ncycles > 0) EXPECT_DOUBLE_EQ(mc.get_acceptance_rates().at("move_x"), 1);
}

TEST_F(TRIQSMCTools, MCGenericBasicRunNCycles0) { test_mc_basic(mc, 0, 1); }

TEST_F(TRIQSMCTools, MCGenericBasicRunCycleLength1) { test_mc_basic(mc, 1000000, 1); }

TEST_F(TRIQSMCTools, MCGenericBasicRunCycleLength27) { test_mc_basic(mc, 10000, 27); }

TEST_F(TRIQSMCTools, MCGenericStopCallback) {
  auto params          = mc.get_run_params();
  params.stop_callback = [this]() {
    if (mc.get_config_id() == 100) return true;
    return false;
  };
  EXPECT_EQ(mc.accumulate(params), 1);
  mc.collect_results(params.comm);
  EXPECT_LT(mc.get_percent(), 0);
  EXPECT_EQ(mc.get_current_cycle_number(), 100);
  EXPECT_EQ(mc.get_nmeasures(), 100);
  EXPECT_EQ(mc.get_config_id(), 100);
  EXPECT_DOUBLE_EQ(mc.get_acceptance_rates().at("move_x"), 1);
}

TEST_F(TRIQSMCTools, MCGenericAfterCycleDuty) {
  int counter                        = 0;
  auto params                        = mc.get_run_params();
  params.ncycles                     = 100;
  params.continue_after_ncycles_done = false; // assert exact cycle counts
  params.after_cycle_duty            = [&counter]() { ++counter; };
  EXPECT_EQ(mc.accumulate(params), 0);
  mc.collect_results(params.comm);
  EXPECT_DOUBLE_EQ(mc.get_percent(), 100);
  EXPECT_EQ(mc.get_current_cycle_number(), params.ncycles);
  EXPECT_EQ(mc.get_nmeasures(), params.ncycles);
  EXPECT_EQ(mc.get_config_id(), params.ncycles * params.cycle_length);
  EXPECT_DOUBLE_EQ(mc.get_acceptance_rates().at("move_x"), 1);
}

TEST_F(TRIQSMCTools, MCGenericWarmuup) {
  auto params                        = mc.get_run_params();
  params.ncycles                     = 100;
  params.continue_after_ncycles_done = false; // assert exact cycle counts
  EXPECT_EQ(mc.warmup(params), 0);
  EXPECT_DOUBLE_EQ(mc.get_percent(), 100);
  EXPECT_EQ(mc.get_current_cycle_number(), params.ncycles);
  EXPECT_EQ(mc.get_nmeasures(), 0);
  EXPECT_EQ(mc.get_config_id(), params.ncycles * params.cycle_length);
}

TEST_F(TRIQSMCTools, MCGenericContinueAfterNCyclesDone) {
  auto params                        = mc.get_run_params();
  params.ncycles                     = static_cast<std::int64_t>(1000000) * (comm.rank() + 1);
  params.continue_after_ncycles_done = true;
  params.check_cycles_interval       = 0.01;
  EXPECT_EQ(mc.accumulate(params), 0);
  mc.collect_results(params.comm);
  EXPECT_GE(mc.get_percent(), 100);
  EXPECT_GE(mc.get_current_cycle_number(), params.ncycles);
  EXPECT_GE(mc.get_nmeasures(), params.ncycles);
  EXPECT_GE(mc.get_config_id(), params.ncycles * params.cycle_length);
  EXPECT_DOUBLE_EQ(mc.get_acceptance_rates().at("move_x"), 1);
}

TEST_F(TRIQSMCTools, MCGenericOvertimeDutyLockstep) {
  // Overtime cycles (continue_after_ncycles_done with ranks finishing at different times) must not run
  // the after-cycle duty: it executes exactly ncycles times on EVERY rank, so duties and move calibrates
  // that communicate stay in lockstep (a rank-dependent call count deadlocks collective duties).
  std::int64_t duty_count      = 0;
  auto params                  = mc.get_run_params();
  params.ncycles               = 100;
  params.check_cycles_interval = 0.01;
  params.after_cycle_duty      = [this, &duty_count]() {
    ++duty_count;
    // slow down rank 0 so all other ranks reach ncycles first and cycle in overtime
    if (comm.rank() == 0) std::this_thread::sleep_for(std::chrono::milliseconds{2});
  };
  EXPECT_EQ(mc.accumulate(params), 0);
  EXPECT_EQ(duty_count, params.ncycles);
  EXPECT_GE(mc.get_current_cycle_number(), params.ncycles);
  // ranks that finished early kept measuring during overtime
  if (mpi::has_env && comm.size() > 1 && comm.rank() != 0) EXPECT_GT(mc.get_nmeasures(), params.ncycles);
  mc.collect_results(params.comm);
}

TEST_F(TRIQSMCTools, MCGenericCommunicatorSeeding) {
  // the communicator constructor gives the same stream as the equivalently seeded random_generator
  auto mc_keyed = triqs::mc_tools::mc_generic<double>{"mt19937_64", 198, comm, 0};
  auto rng      = triqs::mc_tools::random_generator{"mt19937_64", 198, comm};
  for (int i = 0; i < 100; ++i) EXPECT_DOUBLE_EQ(mc_keyed.get_rng()(), rng());
}

// x = +-1, redrawn at random by an accepted move (probability q): <x_t x_{t+k}> = (1 - q)^k, so tau = -1 / ln(1 - q) moves.
struct move_redraw {
  std::reference_wrapper<int> x;
  std::reference_wrapper<triqs::mc_tools::random_generator> rng;
  double q;
  int new_x = 1;
  double attempt() {
    new_x = rng.get()(2) == 0 ? -1 : 1;
    return q;
  }
  double accept() {
    x.get() = new_x;
    return 1.0;
  }
};

TEST(TRIQSMCToolsAutoCycle, AutocorrelationAndCycleLength) {
  double const q = 0.05, tau = -1 / std::log(1 - q); // 19.5 moves
  int x          = 1;
  triqs::mc_tools::mc_generic<double> mc{"mt19937_64", 0x12af5988ull, 0};
  mc.add_move(move_redraw{x, mc.get_rng(), q}, "redraw");
  auto params                        = mc.get_run_params();
  params.continue_after_ncycles_done = false; // exact cycle counts

  // a constant observable has no tau and must not spoil that of x; the log binning's last level, of 64 to 128 bins,
  // gives tau to about 20 %
  params.ncycles = 2'000'000;
  EXPECT_EQ(mc.measure_autocorrelation(params, [&x](std::vector<double> &v) { v = {1.0, double(x)}; }), 0);
  auto const &cl = mc.get_cycle_length();
  EXPECT_TRUE(cl.tau_resolved);
  EXPECT_NEAR(cl.tau, tau, 0.5 * tau);

  // 100 calibration cycles of L1 = round(tau) moves (moves and measurements timed apart), then 1900 of the chosen
  // length, all measured
  params.ncycles      = 2000;
  auto const id0      = mc.get_config_id();
  std::int64_t const L1 = std::llround(cl.tau);
  EXPECT_EQ(mc.accumulate_auto_cycle(params, 1000), 0);
  EXPECT_GE(cl.length, 1);
  EXPECT_LE(cl.length, 1000);
  EXPECT_EQ(mc.get_nmeasures(), 2000);
  EXPECT_EQ(mc.get_config_id() - id0, 100 * L1 + 1900 * cl.length);
  EXPECT_GE(cl.measure_moves, 0);

  // a later run counts afresh
  params.ncycles = 10;
  EXPECT_EQ(mc.accumulate(params), 0);
  EXPECT_EQ(mc.get_nmeasures(), 10);

  // fewer than 64 samples over all ranks: unresolved
  params.ncycles = 50 / mpi::communicator{}.size();
  EXPECT_EQ(mc.measure_autocorrelation(params, [&x](std::vector<double> &v) { v = {double(x)}; }), 0);
  EXPECT_FALSE(cl.tau_resolved);
  EXPECT_EQ(cl.tau, 0);
}

// the series ends once the first rank's is 200 of its own tau long (a power of two >= 1024), far before ncycles; the
// calibration stretch is 100 cycles at most, for a run whose ncycles only a time limit would end
TEST(TRIQSMCToolsAutoCycle, SeriesLengthAndCalibrationCap) {
  double const q = 0.05, tau = -1 / std::log(1 - q); // 19.5 moves
  int x          = 1;
  triqs::mc_tools::mc_generic<double> mc{"mt19937_64", 0x12af5988ull, 0};
  mc.add_move(move_redraw{x, mc.get_rng(), q}, "redraw");
  auto params                        = mc.get_run_params();
  params.continue_after_ncycles_done = false;

  params.ncycles  = 2'000'000;
  auto const id0  = mc.get_config_id();
  EXPECT_EQ(mc.measure_autocorrelation(params, [&x](std::vector<double> &v) { v = {double(x)}; }), 0);
  auto const n    = mc.get_config_id() - id0;
  auto const &cl  = mc.get_cycle_length();
  EXPECT_TRUE(cl.tau_resolved);
  EXPECT_NEAR(cl.tau, tau, 0.5 * tau);
  // the first rank to end its series ends every rank's: that one is a power of two, long enough (its own tau estimate
  // is within a factor 2); every rank stops far below ncycles (200 tau ~ 3900, the next powers of two)
  bool const first = (n & (n - 1)) == 0 and double(n) >= 100 * tau;
  EXPECT_TRUE(mpi::all_reduce(int(first), mpi::communicator{}, MPI_MAX));
  EXPECT_LE(n, 65536);

  // ncycles / 20 = 500 above the cap: 100 calibration cycles, then the chosen length
  params.ncycles        = 10000;
  auto const id1        = mc.get_config_id();
  std::int64_t const L1 = std::llround(cl.tau);
  EXPECT_EQ(mc.accumulate_auto_cycle(params, 1000), 0);
  EXPECT_EQ(mc.get_nmeasures(), 10000);
  EXPECT_EQ(mc.get_config_id() - id1, 100 * L1 + 9900 * cl.length);
}

// x relaxes from 1000 to 0 in about 1 / a = 100 moves, with uniform noise (an equilibrium spread of about 2)
struct move_relax {
  std::reference_wrapper<double> x;
  std::reference_wrapper<triqs::mc_tools::random_generator> rng;
  double a;
  double new_x = 0;
  double attempt() {
    new_x = (1 - a) * x.get() + rng.get()() - 0.5;
    return 1.0;
  }
  double accept() {
    x.get() = new_x;
    return 1.0;
  }
};

TEST(TRIQSMCToolsAutoWarmup, SettlesAfterTheTransient) {
  double x = 1000;
  triqs::mc_tools::mc_generic<double> mc{"mt19937_64", 0x3c6ef372ull, 0};
  mc.add_move(move_relax{x, mc.get_rng(), 0.01}, "relax");
  auto params         = mc.get_run_params();
  params.ncycles                     = 100000;
  params.cycle_length                = 1;
  params.continue_after_ncycles_done = false; // exact cycle counts

  // the transient at cycle n / 2 is 1000 exp(-0.01 n / 2): above the noise for n < ~1200, where the rule must not stop;
  // well below it from n ~ 2000 on, so the doubling stages end at 6400 cycles at the latest
  EXPECT_EQ(mc.warmup_auto(params, [&x] { return x; }), 0);
  auto const n = mc.get_current_cycle_number();
  EXPECT_GE(n, 1600);
  EXPECT_LE(n, 6400);
  EXPECT_LT(std::abs(x), 10);

  // an order that never fluctuates has settled at once (two stages)
  triqs::mc_tools::mc_generic<double> mc0{"mt19937_64", 0x3c6ef372ull, 0};
  double y = 0;
  mc0.add_move(move_relax{y, mc0.get_rng(), 0.01}, "relax");
  EXPECT_EQ(mc0.warmup_auto(params, [] { return 3.0; }), 0);
  EXPECT_EQ(mc0.get_current_cycle_number(), 200);

  // a stationary order of 1000 with an autocorrelation time (1000 moves) far longer than the first windows: the binning
  // underestimates the drift's error there, and the 1 % floor ends the warmup at the first two stages anyway
  triqs::mc_tools::mc_generic<double> mc1{"mt19937_64", 0x3c6ef372ull, 0};
  double z = 0;
  mc1.add_move(move_relax{z, mc1.get_rng(), 0.001}, "relax");
  EXPECT_EQ(mc1.warmup_auto(params, [&z] { return 1000 + z; }), 0);
  EXPECT_EQ(mc1.get_current_cycle_number(), 200);
}

TEST_F(TRIQSMCTools, MCGenericPropagateException) {
  if (comm.size() != 1) {
    auto params                     = mc.get_run_params();
    params.ncycles                  = -1;
    params.propagate_exception      = true;
    params.check_exception_interval = 0.1;
    params.after_cycle_duty         = [this]() {
      if (comm.rank() == 0 && mc.get_config_id() == 10) throw std::runtime_error("Some exception on rank 0!");
    };
    bool exc_caught = false;
    try {
      mc.accumulate(params);
    } catch (std::exception const &e) {
      fmt::print("[Rank {}] Exception caught: {}\n", comm.rank(), e.what());
      exc_caught = true;
    }
    EXPECT_TRUE(exc_caught);
  }
}

MAKE_MAIN;

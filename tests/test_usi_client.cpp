#include "match/usi_client.hpp"

#include <catch2/catch_test_macros.hpp>

using luna::match::EngineOption;
using luna::match::EngineSpec;
using luna::match::EvalKind;
using luna::match::ExpectedEval;

TEST_CASE("the engine's eval lines are recognised by kind", "[usi_client]") {
  CHECK(EvalKind("info string eval nnue nets/gen10-s3125-g1.nnue (avx2)") == "nnue");
  CHECK(EvalKind("info string eval hand-written") == "hand-written");
}

TEST_CASE("lines that only mention eval are not taken for a report", "[usi_client]") {
  // What the engine says around a failed load, and the eval dump option's
  // replies, all start the same way and none of them is the answer.
  CHECK(EvalKind("info string EvalFile failed: no such file").empty());
  CHECK(EvalKind("info string no eval.nnue beside the engine; set EvalFile to use a network")
            .empty());
  CHECK(EvalKind("info string eval dump every 64").empty());
  CHECK(EvalKind("info string eval dump off, 10 of 20 evaluations written").empty());
  CHECK(EvalKind("readyok").empty());
}

TEST_CASE("an EvalFile option implies which evaluation to expect", "[usi_client]") {
  EngineSpec spec;
  CHECK(ExpectedEval(spec).empty());

  spec.options.push_back(EngineOption{"Threads", "1"});
  CHECK(ExpectedEval(spec).empty());

  spec.options.push_back(EngineOption{"EvalFile", "nets/a.nnue"});
  CHECK(ExpectedEval(spec) == "nnue");

  // The last EvalFile is the one the engine ends up with.
  spec.options.push_back(EngineOption{"EvalFile", ""});
  CHECK(ExpectedEval(spec) == "hand-written");
}

TEST_CASE("an explicit expectation wins over the options", "[usi_client]") {
  EngineSpec spec;
  spec.options.push_back(EngineOption{"EvalFile", ""});
  spec.expect_eval = "nnue";
  CHECK(ExpectedEval(spec) == "nnue");

  // Without EvalFile the engine may pick up an eval.nnue beside it, so this
  // is the only way to say the hand-written evaluation is the one wanted.
  EngineSpec plain;
  plain.expect_eval = "hand-written";
  CHECK(ExpectedEval(plain) == "hand-written");
}

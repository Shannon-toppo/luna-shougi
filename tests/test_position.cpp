#include "core/position.hpp"

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/movegen.hpp"

namespace {

using luna::Color;
using luna::Move;
using luna::MoveFromUsi;
using luna::Position;
using luna::Square;

Position FromSfen(const std::string& sfen) {
  Position pos;
  REQUIRE(pos.SetSfen(sfen));
  return pos;
}

}  // namespace

TEST_CASE("square numbering matches USI notation", "[position]") {
  REQUIRE(luna::MakeSquare(9, 1) == 0);
  REQUIRE(luna::MakeSquare(1, 1) == 8);
  REQUIRE(luna::MakeSquare(1, 9) == 80);
  REQUIRE(luna::SquareToUsi(luna::MakeSquare(7, 7)) == "7g");
  REQUIRE(luna::SquareFromUsi("7g") == luna::MakeSquare(7, 7));
  REQUIRE(luna::SquareFromUsi("0a") == luna::kSquareNone);
  REQUIRE(luna::SquareFromUsi("7j") == luna::kSquareNone);

  for (Square sq = 0; sq < luna::kSquareNb; ++sq) {
    REQUIRE(luna::MakeSquare(luna::FileOf(sq), luna::RankOf(sq)) == sq);
  }
}

TEST_CASE("a default position is the start position", "[position]") {
  const Position pos;
  REQUIRE(pos.ToSfen() == luna::kStartSfen);
  REQUIRE(pos.SideToMove() == luna::kBlack);
  REQUIRE(pos.GamePly() == 1);
  REQUIRE(pos.KingSquare(luna::kBlack) == luna::MakeSquare(5, 9));
  REQUIRE(pos.KingSquare(luna::kWhite) == luna::MakeSquare(5, 1));
  REQUIRE(pos.PieceOn(luna::MakeSquare(7, 7)) == luna::MakePiece(luna::kBlack, luna::kPawn));
}

TEST_CASE("sfen survives a round trip", "[position][sfen]") {
  const std::vector<std::string> sfens = {
      luna::kStartSfen,
      "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
      "R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1",
      "9/9/9/9/9/9/9/9/9 w - 42",
  };
  for (const std::string& sfen : sfens) {
    const Position pos = FromSfen(sfen);
    REQUIRE(pos.ToSfen() == sfen);
  }
}

TEST_CASE("hand pieces parse regardless of the order they are written", "[position][sfen]") {
  const Position canonical =
      FromSfen("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1");
  const Position shuffled =
      FromSfen("l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w GR5pnsg 1");

  REQUIRE(shuffled.ToSfen() == canonical.ToSfen());
  REQUIRE(shuffled.Key() == canonical.Key());
  REQUIRE(shuffled.HandCount(luna::kWhite, luna::kPawn) == 5);
  REQUIRE(shuffled.HandCount(luna::kBlack, luna::kRook) == 1);
  REQUIRE(shuffled.HandCount(luna::kBlack, luna::kGold) == 1);
  REQUIRE(shuffled.HandCount(luna::kWhite, luna::kGold) == 1);
}

TEST_CASE("malformed sfen is rejected and leaves the position untouched", "[position][sfen]") {
  const std::vector<std::string> bad = {
      "",
      "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1 b - 1",              // eight ranks
      "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNLL b - 1",   // ten files
      "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL x - 1",    // bad side
      "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b K 1",    // king in hand
      "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - x",    // bad move number
      "+Gnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",   // golds never promote
      "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL+ b - 1",   // dangling '+'
  };
  Position pos;
  for (const std::string& sfen : bad) {
    INFO("sfen: " << sfen);
    REQUIRE_FALSE(pos.SetSfen(sfen));
    REQUIRE(pos.ToSfen() == luna::kStartSfen);
  }
}

TEST_CASE("do and undo restore the position exactly", "[position]") {
  Position pos;
  const std::string before = pos.ToSfen();
  const uint64_t key_before = pos.Key();

  pos.DoMove(MoveFromUsi("7g7f"));
  REQUIRE(pos.SideToMove() == luna::kWhite);
  REQUIRE(pos.GamePly() == 2);
  REQUIRE(pos.PieceOn(luna::MakeSquare(7, 6)) == luna::MakePiece(luna::kBlack, luna::kPawn));
  REQUIRE(pos.PieceOn(luna::MakeSquare(7, 7)) == luna::kNoPiece);
  REQUIRE(pos.Key() != key_before);

  pos.UndoMove();
  REQUIRE(pos.ToSfen() == before);
  REQUIRE(pos.Key() == key_before);
  REQUIRE(pos.UndoableMoves() == 0);
}

TEST_CASE("capturing puts the unpromoted piece in hand", "[position]") {
  // A promoted black pawn on 5b captures white's gold on 4a and comes back as a
  // plain pawn when the move is taken back.
  Position pos = FromSfen("4kg3/4+P4/9/9/9/9/9/9/4K4 b - 1");
  pos.DoMove(MoveFromUsi("5b4a"));

  REQUIRE(pos.HandCount(luna::kBlack, luna::kGold) == 1);
  REQUIRE(pos.PieceOn(luna::MakeSquare(4, 1)) == luna::MakePiece(luna::kBlack, luna::kProPawn));
  REQUIRE(pos.Key() == pos.ComputeKey());

  pos.UndoMove();
  REQUIRE(pos.HandCount(luna::kBlack, luna::kGold) == 0);
  REQUIRE(pos.ToSfen() == "4kg3/4+P4/9/9/9/9/9/9/4K4 b - 1");
}

TEST_CASE("promotion is undone back to the unpromoted piece", "[position]") {
  Position pos = FromSfen("4k4/9/4P4/9/9/9/9/9/4K4 b - 1");
  pos.DoMove(MoveFromUsi("5c5b+"));
  REQUIRE(pos.PieceOn(luna::MakeSquare(5, 2)) == luna::MakePiece(luna::kBlack, luna::kProPawn));

  pos.UndoMove();
  REQUIRE(pos.PieceOn(luna::MakeSquare(5, 3)) == luna::MakePiece(luna::kBlack, luna::kPawn));
  REQUIRE(pos.ToSfen() == "4k4/9/4P4/9/9/9/9/9/4K4 b - 1");
}

TEST_CASE("dropping and taking back restores the hand", "[position]") {
  Position pos = FromSfen("4k4/9/9/9/9/9/9/9/4K4 b P 1");
  pos.DoMove(MoveFromUsi("P*5e"));
  REQUIRE(pos.HandCount(luna::kBlack, luna::kPawn) == 0);
  REQUIRE(pos.PieceOn(luna::MakeSquare(5, 5)) == luna::MakePiece(luna::kBlack, luna::kPawn));
  REQUIRE(pos.Key() == pos.ComputeKey());

  pos.UndoMove();
  REQUIRE(pos.HandCount(luna::kBlack, luna::kPawn) == 1);
  REQUIRE(pos.ToSfen() == "4k4/9/9/9/9/9/9/9/4K4 b P 1");
}

TEST_CASE("the incremental key tracks the recomputed key through a game", "[position][zobrist]") {
  Position pos;
  // A deterministic walk through the move list: always take the same index so
  // the test covers captures, promotions and drops without a random source.
  const uint64_t start_key = pos.Key();
  std::vector<uint64_t> keys;
  for (int i = 0; i < 40; ++i) {
    const luna::MoveList moves = luna::movegen::GenerateLegal(pos);
    if (moves.Empty()) break;
    keys.push_back(pos.Key());
    pos.DoMove(moves[(i * 7 + 3) % moves.Size()]);
    INFO("after move " << i);
    REQUIRE(pos.Key() == pos.ComputeKey());
  }
  REQUIRE(pos.UndoableMoves() == static_cast<int>(keys.size()));

  while (pos.UndoableMoves() > 0) {
    pos.UndoMove();
    REQUIRE(pos.Key() == keys[pos.UndoableMoves()]);
    REQUIRE(pos.Key() == pos.ComputeKey());
  }
  REQUIRE(pos.Key() == start_key);
  REQUIRE(pos.ToSfen() == luna::kStartSfen);
}

TEST_CASE("attack queries see sliders, steppers and jumps", "[position][attacks]") {
  // Black rook 5e, black knight 3g, black horse 9i, white king 5a.
  const Position pos = FromSfen("4k4/9/9/9/4R4/9/6N2/9/+B8 b - 1");
  const Color black = luna::kBlack;

  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(5, 1), black));   // rook up the file
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(1, 5), black));   // rook across the rank
  REQUIRE_FALSE(pos.IsSquareAttacked(luna::MakeSquare(4, 4), black));
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(4, 5), black));   // knight jump to 4e
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(2, 5), black));   // knight jump to 2e
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(8, 8), black));   // horse diagonal
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(9, 8), black));   // horse single step
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(8, 9), black));   // horse single step
  REQUIRE_FALSE(pos.IsSquareAttacked(luna::MakeSquare(7, 9), black));
}

TEST_CASE("a rook is blocked by the piece in front of it", "[position][attacks]") {
  // Black rook 5i, black pawn 5e. The rook still "attacks" the square its own
  // pawn stands on, but nothing beyond it. 5d is reached by the pawn, not the
  // rook, so look one square further for the shielded squares.
  const Position pos = FromSfen("4k4/9/9/9/4P4/9/9/9/4RK3 b - 1");
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(5, 5), luna::kBlack));
  REQUIRE(pos.IsSquareAttacked(luna::MakeSquare(5, 4), luna::kBlack));  // the pawn
  REQUIRE_FALSE(pos.IsSquareAttacked(luna::MakeSquare(5, 3), luna::kBlack));
  REQUIRE_FALSE(pos.IsSquareAttacked(luna::MakeSquare(5, 1), luna::kBlack));
}

TEST_CASE("a fresh position has repeated nothing", "[position][repetition]") {
  const Position pos;

  REQUIRE_FALSE(pos.IsRepetition());
}

TEST_CASE("shuffling both kings back and forth repeats the position",
          "[position][repetition]") {
  Position pos;
  const uint64_t start_key = pos.Key();

  for (const char* move : {"5i5h", "5a5b", "5h5i"}) {
    pos.DoMove(MoveFromUsi(move));
    REQUIRE_FALSE(pos.IsRepetition());
  }

  pos.DoMove(MoveFromUsi("5b5a"));

  REQUIRE(pos.Key() == start_key);
  REQUIRE(pos.IsRepetition());
}

TEST_CASE("a repetition after a capture is still found", "[position][repetition]") {
  // The scan stops at the capture because nothing before it can come back,
  // but everything after it still has to be looked at.
  Position pos = FromSfen("4k4/7b1/9/9/9/9/9/1B7/4K4 b - 1");
  pos.DoMove(MoveFromUsi("8h2b+"));
  const uint64_t after_capture = pos.Key();

  for (const char* move : {"5a5b", "5i5h", "5b5a", "5h5i"}) {
    pos.DoMove(MoveFromUsi(move));
  }

  REQUIRE(pos.Key() == after_capture);
  REQUIRE(pos.IsRepetition());
}

TEST_CASE("a null move changes the side to move and nothing else", "[position]") {
  Position pos = FromSfen("ln1gkg1nl/2r2s1p1/pp1s1p2p/2p1PbPR1/3pp4/2P6/PP1P1P2P/1BS1KS3/LN1G1G1NL b Pp 29");
  const std::string before = pos.ToSfen();
  const uint64_t key = pos.Key();

  pos.DoNullMove();

  REQUIRE(pos.SideToMove() == luna::kWhite);
  REQUIRE(pos.Key() != key);
  // The incremental key has to agree with one computed from scratch, which is
  // what says the side-to-move term was the only thing touched.
  REQUIRE(pos.Key() == pos.ComputeKey());

  pos.UndoNullMove();

  REQUIRE(pos.ToSfen() == before);
  REQUIRE(pos.Key() == key);
  REQUIRE(pos.Key() == pos.ComputeKey());
}

TEST_CASE("a null move is invisible to the move history", "[position]") {
  // Incremental evaluation replays the history to work out what moved. A null
  // move moves nothing, so it must not appear there at all: a move played
  // after one has to look exactly like a move played without one.
  Position pos;
  pos.DoMove(MoveFromUsi("7g7f"));
  const std::string after_one_move = pos.ToSfen();
  const int played = pos.UndoableMoves();

  pos.DoNullMove();
  REQUIRE(pos.UndoableMoves() == played);

  // Black moves again, because the null move handed the turn back.
  pos.DoMove(MoveFromUsi("2g2f"));
  REQUIRE(pos.UndoableMoves() == played + 1);
  REQUIRE(pos.UndoAt(played).move == MoveFromUsi("2g2f"));

  pos.UndoMove();
  pos.UndoNullMove();

  REQUIRE(pos.ToSfen() == after_one_move);
  REQUIRE(pos.Key() == pos.ComputeKey());
}

TEST_CASE("GivesCheck matches DoMove plus InCheck across legal moves", "[position][attacks]") {
  const std::array<const char*, 9> kSfens = {
      luna::kStartSfen,
      "ln1gkg1nl/2r2s1p1/pp1s1p2p/2p1PbPR1/3pp4/2P6/PP1P1P2P/1BS1KS3/LN1G1G1NL b Pp 29",
      "ln1g3nl/1r1k1+B1g1/3p4p/1p3pP2/p3pr3/1PPP2S2/P2S1P2P/4KS3/LN1G1G2+p w Sbnl4p 70",
      "+P2gk2n1/3sr1s1l/p1ppp1p2/1b5l1/1N1L1pN1p/2G4P1/P2S1PP1P/4R1S2/L2GKG2+p b Pbn3p 61",
      // Discovered check by file rook, rank rook, diagonal bishop, and lance.
      "4k4/9/4S4/4R4/9/9/9/9/4K4 b RBGSLNP 1",
      "k2S2R2/9/9/9/9/9/9/9/8K b RBGSLNP 1",
      "4k4/9/2S6/1B7/9/9/9/9/4K4 b RBGSLNP 1",
      "4k4/9/4P4/4L4/9/9/9/9/4K4 b RBGSLNP 1",
      // White discovered lance check from north and promotion checks.
      "4l4/4p4/9/9/9/9/4K4/9/8k w rbgslnp 1",
  };

  for (const char* sfen : kSfens) {
    Position pos = FromSfen(sfen);
    const luna::MoveList moves = luna::movegen::GenerateLegal(pos);
    for (int i = 0; i < moves.Size(); ++i) {
      const luna::Move m = moves[i];
      const bool predicted = pos.GivesCheck(m);
      pos.DoMove(m);
      const bool actual = pos.InCheck();
      pos.UndoMove();
      INFO("sfen=" << sfen << " move=" << luna::ToUsi(m));
      REQUIRE(predicted == actual);
    }
  }

  // Edge case: opponent has no king on the board.
  Position no_king = FromSfen("9/9/9/9/9/9/9/9/4K4 b R 1");
  REQUIRE_FALSE(no_king.GivesCheck(MoveFromUsi("R*5e")));
}

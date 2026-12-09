CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic -Iinclude

.PHONY: all run test clean

all: tictactoe_trap_rl

tictactoe_trap_rl: src/main.cpp include/tictactoe/*.hpp
	$(CXX) $(CXXFLAGS) src/main.cpp -o tictactoe_trap_rl

test_engine: tests/test_engine.cpp include/tictactoe/*.hpp
	$(CXX) $(CXXFLAGS) tests/test_engine.cpp -o test_engine

test: test_engine
	./test_engine

run: tictactoe_trap_rl
	./tictactoe_trap_rl

clean:
	rm -f tictactoe_trap_rl test_engine

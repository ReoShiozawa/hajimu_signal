HAJIMU ?= ../../../jp/nihongo
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
TARGET := hajimu_signal.hjp

PYTHON ?= python3
ifeq ($(shell uname -s),Darwin)
LDLIBS += -framework Accelerate
else
LDLIBS += -lopenblas
endif
.PHONY: all test
all: $(TARGET)
$(TARGET): plugin.cpp $(wildcard *.hpp *.h) Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I. -fPIC -shared $(LDFLAGS) plugin.cpp $(LDLIBS) -o $@
test: all
	$(PYTHON) tests/regression.py "$(HAJIMU)"

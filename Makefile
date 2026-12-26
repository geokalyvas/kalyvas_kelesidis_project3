CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -march=native -fopenmp `pkg-config --cflags opencv4` -isystem /usr/include/eigen3
LDFLAGS = -fopenmp `pkg-config --libs opencv4`

TARGET = verify
SRCS = main.cpp image_processing.cpp geometry.cpp evaluation.cpp search_methods.cpp lsh.cpp hypercube.cpp ivfflat.cpp ivfpq.cpp
OBJS = $(SRCS:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)

.PHONY: all clean
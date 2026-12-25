CXX      = clang++
OBJCXX   = clang++
METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -I native -I src -I include
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
METALFLAGS  = -std=metal4.1 -O3 -ffast-math -I metal
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: metallib dylib test http
dylib: build/libqwen38_metal.dylib
test: build/qwen38-test
http: build/qwen38-http
metallib: build/qwen38.metallib

build:
	mkdir -p build

build/kernels_qwen38.air: metal/kernels_qwen38.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_qwen38.metal -o $@

build/qwen38.metallib: build/kernels_qwen38.air
	$(METALLIB) $< -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/libqwen38_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/qwen38-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/qwen38-http: build/http_server.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build

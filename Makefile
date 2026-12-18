BIN := bin/vllm-module

.PHONY: build test lint clean

build: $(BIN)

$(BIN): go.mod go.sum $(shell find . -name '*.go')
	go build -o $(BIN) ./cmd/module

module.tar.gz: $(BIN) meta.json
	tar czf module.tar.gz $(BIN) meta.json

test:
	go test -race ./...

lint:
	gofmt -l .
	go vet ./...

clean:
	rm -rf bin module.tar.gz

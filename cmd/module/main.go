// Package main is the Viam module entrypoint for viam:vllm.
package main

import (
	"go.viam.com/rdk/module"
	"go.viam.com/rdk/resource"
	"go.viam.com/rdk/services/chatmodel"

	"github.com/viam-modules/vllm"
)

func main() {
	module.ModularMain(resource.APIModel{API: chatmodel.API, Model: vllm.Model})
}

//go:build !(js && wasm)

package heuristicv2

// Yield is a zero-cost no-op on native builds where goroutines run preemptively.
func Yield() {}

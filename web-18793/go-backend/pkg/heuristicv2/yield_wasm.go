//go:build js && wasm

package heuristicv2

import "time"

// Yield cooperatively yields the single-threaded js/wasm runtime to the JS event loop
// so Worker abort messages and persistAck responses are delivered promptly (< 10ms).
func Yield() {
	time.Sleep(time.Millisecond)
}

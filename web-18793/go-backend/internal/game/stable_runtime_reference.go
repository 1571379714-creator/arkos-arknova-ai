//go:build !fastclone

package game

func StableRuntimeFeatures() string { return "json-copy-reference+uncached-geometry" }

//go:build fastclone

package game

func StableRuntimeFeatures() string { return "typed-deep-copy+bounded-geometry-cache" }

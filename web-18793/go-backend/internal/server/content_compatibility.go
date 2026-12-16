package server

import (
	_ "embed"
	"encoding/json"
)

// An audited update with unchanged earlier execution paths may replay one exact
// earlier build. Audit all recorded states, private projections and continuations.
// A later rules/content edit changes the target fingerprint and closes this
// exception automatically. Never allow every save of the same major version.
//
//go:embed data/content-compatibility.json
var contentCompatibilityJSON []byte

type contentCompatibilityEntry struct {
	Version int    `json:"version"`
	From    string `json:"from"`
	To      string `json:"to"`
}

func compatibleContent(version int, saved, current string) bool {
	if saved == current {
		return true
	}
	var entries []contentCompatibilityEntry
	if json.Unmarshal(contentCompatibilityJSON, &entries) != nil {
		return false
	}
	for _, entry := range entries {
		if entry.Version == version && entry.From == saved && entry.To == current {
			return true
		}
	}
	return false
}

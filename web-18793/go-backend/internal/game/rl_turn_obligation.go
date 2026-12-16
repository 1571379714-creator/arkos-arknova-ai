//go:build rlbridge

package game

// RLPreviewTurnObligation is a diagnostic of an unexecuted parameter command,
// NOT a legal mask. In particular, "revision-required" does not establish that
// official rules forbid attempting this turn. Until that contract is resolved,
// preserve the option and keep certification gated instead of inventing a rule.
func RLPreviewTurnObligation(s *State, c Command) (string, error) {
	m, _, _, err := rlProjectedModel(s, c.Player)
	if err != nil {
		return "unverified", err
	}
	m.VenomRemovedOwn, m.VenomSettled = s.VenomRemovedOwn, s.VenomSettled
	next, err := Apply(m, c)
	if err != nil {
		return "immediate-rule-rejection", err
	}
	if InformationBoundary(m, next) != "" || DecisionPlayer(next) >= 0 && DecisionPlayer(next) != c.Player {
		return "outcome-dependent", nil
	}
	if next.Active != m.Active || next.Phase == "ended" {
		return "completed", nil
	}
	if next.hasOptionalTurnOperation() {
		return "unverified", nil
	}
	status, err := next.VenomTurnObligation()
	if status == "pending" {
		return "unverified", err
	}
	return status, err
}

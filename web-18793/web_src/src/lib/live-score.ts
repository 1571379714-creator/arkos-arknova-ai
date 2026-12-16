// Mirrors the public-track calculation in internal/game/state.go BGAScore.
// Pending final-scoring rewards remain excluded until the server awards them.
export function liveScore(appeal:number, conservation:number):number {
 return appeal-(conservation<=10?114-2*conservation:124-3*conservation)+100;
}

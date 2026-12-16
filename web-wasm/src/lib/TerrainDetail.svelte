<script lang="ts">export let x=0;export let y=0;export let terrain='land';export let prefix='terrain';</script>
<g transform={`translate(${x} ${y})`} pointer-events="none" aria-hidden="true">
 {#if terrain==='water'}<path d="M-12-21Q-5-19 0-22T12-20Q17-13 19-8T23 1Q18 8 15 12T10 21Q2 18-3 21T-14 19Q-16 10-20 6T-23-2Q-19-8-17-12T-12-21Z" fill={`url(#${prefix}-water)`} stroke="#acd4b0" stroke-width="2"/><path d="M-10-17q8 3 18-1M-16 7q7 5 16 2m-4 8 10-2" fill="none" stroke="#abdad5" stroke-width=".8" opacity=".8"/>
 {:else if terrain==='rock'}<path d="M-24 14L-21 2-13-4 0-8 17-5 24 8 20 21 4 24-16 22Z" fill="#6b79634d"/><path d="M-21 10L-19-3-11-11 0-8 7 4 2 15-9 20Z" fill="#7b8194" stroke="#646d7c"/><path d="M-19-3L-11-11 0-8-5 2-17 5Z" fill="#d2d0d0"/><path d="M-17 5L-5 2 2 15-9 20Z" fill="#a8adb7"/><path d="M-4-8L-2-22 9-25 20-15 22-3 13 8 3 3Z" fill="#989cad" stroke="#686d81"/><path d="M-2-22L9-25 13-13 4-7-4-8Z" fill="#e1dfd6"/><path d="M9-25L20-15 22-3 13-13Z" fill="#bdc0c8"/><path d="M5 10L14 4 22 10 21 20 9 23 3 18Z" fill="#9e9da9" stroke="#6b7280"/><path d="M5 10L14 4 18 12 9 17 3 18Z" fill="#e1ddc9"/>
 {/if}
</g>

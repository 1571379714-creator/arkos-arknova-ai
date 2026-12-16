<script lang="ts">
 export let seat=0;export let size=26;
 const colors=['#b93c37','#3686ba','#72994b','#d6ad32'];
</script>
<svg width={size} height={size*28/24} viewBox="0 0 24 28" aria-hidden="true"><path d="M8 10C2 1 17-3 16 6L14 10 18 15 18 21 23 23V27H1V23L6 21V15Z" fill={colors[seat]} stroke="#263c45" stroke-width="1.5"/><path d="M8 19V15L10 11M3 24H20" stroke="#fff6" stroke-width="1" fill="none"/></svg>
<style>svg{display:block;flex:none}</style>

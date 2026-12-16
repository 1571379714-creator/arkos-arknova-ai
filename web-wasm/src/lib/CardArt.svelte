<script lang="ts">
 import SemanticCardArt from './SemanticCardArt.svelte';
 export let name='';export let tags:string[]=[];export let kind='animal';
 $: sea=tags.includes('sea_animal');
 $: group=tags.find(t=>['bird','primate','herbivore','predator','bear','reptile','petting'].includes(t))||'herbivore';
 $: tree=group==='primate'||group==='bird';
 $: anemone=/ANEMONE|CORAL/.test(name);$: jelly=/JELLYFISH/.test(name);$: ray=/RAY|SKATE/.test(name);$: turtle=/TURTLE|TORTOISE/.test(name);$: snake=/SNAKE|ADDER|VIPER|COBRA|PYTHON/.test(name);$: porcupine=/PORCUPINE|HEDGEHOG/.test(name);$: elephant=/ELEPHANT/.test(name);
</script>
<!-- Original vector field illustrations. No printed card art or platform assets. -->
{#if kind!=='animal'}
 <SemanticCardArt {name} {tags} {kind}/>
{:else}
<svg viewBox="0 0 160 110" preserveAspectRatio="xMidYMid slice" aria-hidden="true" class="card-art">
 <rect width="160" height="110" fill={sea?'#367d8a':tree?'#9daf8c':'#ced5b0'}/>
 <path d="M0 0H115L64 110H0Z" fill="#fcf2b0" opacity=".12"/><path d="M95 0H112L67 110H49Z" fill="#ffffe1" opacity=".09"/>
 {#if sea}
  <path d="M0 86Q33 66 65 84T160 78V110H0" fill="#286573"/><path d="M0 98Q43 80 84 100T160 90V110H0" fill="#204f5b"/>
  <g fill="none" stroke="#8cc4b9" stroke-width="2" opacity=".5"><circle cx="35" cy="18" r="3"/><circle cx="26" cy="32" r="2"/><circle cx="115" cy="24" r="2"/></g>
  <g fill="none" stroke-linecap="round"><path d="M8 110Q21 85 11 71M13 98L24 83M145 110Q137 92 147 77" stroke="#708d63" stroke-width="5"/><path d="M128 109V92L119 83M128 96L139 88M123 88V80" stroke="#d49b81" stroke-width="4"/></g>
 {:else}
  <circle cx="43" cy="28" r="17" fill="#f5e3ae" opacity=".7"/><path d="M0 66L37 38 59 59 95 33 160 65V110H0" fill="#809581" opacity=".6"/><path d="M0 77Q40 61 73 76T160 67V110H0" fill="#718d69"/><path d="M0 98Q49 77 88 96T160 88V110H0" fill="#b4b17b"/>
  {#if tree}<path d="M5 110L24 0H35L17 110M17 59L64 25M132 110L144 0" fill="none" stroke="#615d46" stroke-width="8"/><g fill="#56735a"><ellipse cx="14" cy="9" rx="34" ry="14"/><ellipse cx="59" cy="17" rx="24" ry="12"/><ellipse cx="142" cy="6" rx="39" ry="21"/></g>{/if}
 {/if}
 {#if sea&&anemone}
  <ellipse cx="82" cy="90" rx="36" ry="9" fill="#35535e"/>
  <g stroke-linecap="round" fill="none">{#each [-34,-24,-14,-4,6,16,26,36] as x,i}<path d={`M${80+x*.6} 84Q${80+x*1.4} ${50+i%3*6} ${80+x} ${40+i%2*13}`} stroke={i%2?'#dcad9b':'#c68783'} stroke-width="5"/><path d={`M${80+x*.5} 88Q${80+x*1.5} 65 ${80+x*1.3} 70`} stroke="#efc4a6" stroke-width="4"/>{/each}</g>
  <ellipse cx="80" cy="82" rx="22" ry="8" fill="#e6b492"/><path d="M73 78Q80 87 90 78" stroke="#765b66" fill="none" stroke-width="2"/>
 {:else if sea&&jelly}
  <g fill="none" stroke-linecap="round"><path d="M62 57Q89 74 65 91M73 59Q99 73 79 103M85 57Q71 79 100 94M94 57Q119 79 92 103" stroke="#d7c4b4" stroke-width="2"/><path d="M78 58Q60 78 88 93M87 57Q104 75 88 86" stroke="#b8857b" stroke-width="5"/></g>
  <path d="M51 58Q49 19 81 22Q111 25 112 59Q98 66 87 61Q72 69 51 58Z" fill="#e6d5b9"/><path d="M56 51Q80 13 108 54M80 24Q64 42 74 61M85 26Q102 46 95 61" fill="none" stroke="#b78173" stroke-width="3"/><path d="M52 58Q77 53 111 59" fill="none" stroke="#f5e6cb" stroke-width="4"/>
 {:else if sea&&ray}
  <path d="M82 58Q110 82 127 108" fill="none" stroke="#c0baa1" stroke-width="3"/><path d="M31 51L74 42Q89 25 96 46L130 72Q101 77 82 67Q53 70 31 51Z" fill="#939f95"/><path d="M34 52L75 50 83 64 123 72 91 62 80 43Z" fill="#c1c3ad"/><circle cx="87" cy="45" r="2" fill="#254d52"/>
 {:else if turtle}
  <path d="M48 62L27 46 34 40 64 52M101 56L119 44 128 48 111 68M62 79L51 99 43 94 49 72M95 80L113 94 120 88 108 72" fill="#b5b886"/>
  <ellipse cx="83" cy="64" rx="35" ry="26" fill="#567565" stroke="#c3c897" stroke-width="3"/><path d="M67 42L60 58 67 76 86 88 101 73 107 55 95 42M62 58L78 53 96 59 101 74M78 53L80 37M78 54L78 75 87 85M68 77L78 75 97 79" stroke="#adb881" stroke-width="2" fill="none"/><ellipse cx="117" cy="57" rx="12" ry="8" fill="#c0c499"/><circle cx="123" cy="53" r="1.5" fill="#263f35"/>
 {:else if sea}
  <path d="M30 62Q67 27 112 53L139 37 134 61 143 82 115 72Q69 96 30 62Z" fill="#bad4c3"/><path d="M31 61Q69 31 115 55L137 43 132 60Q78 53 31 65Z" fill="#526f79"/><path d="M71 45L84 24 89 47M82 79L92 94 98 77" fill="#567f84"/><path d="M55 49Q48 62 56 73M61 47Q53 61 62 76" fill="none" stroke="#749da0" stroke-width="2"/><circle cx="43" cy="59" r="2" fill="#173b49"/>
 {:else if snake}
  <path d="M35 92Q15 72 56 72L102 79Q138 80 129 62L96 51Q82 46 99 42L119 44" fill="none" stroke="#384f45" stroke-width="18" stroke-linecap="round"/><path d="M36 89Q19 76 55 76L102 83Q137 84 133 62" fill="none" stroke="#b8b283" stroke-width="4"/><path d="M47 72L54 81 62 73 71 81 78 73 88 83 98 75 108 82 115 74" fill="none" stroke="#887654" stroke-width="4"/><path d="M110 37Q130 36 133 45L122 51 108 47Z" fill="#b1aa78"/><circle cx="124" cy="41" r="2" fill="#2b4038"/>
 {:else if group==='reptile'}
  <path d="M35 91Q11 61 47 65L109 56 127 46 141 57 127 66 105 68 52 79Q26 73 37 91Z" fill="#678566"/><path d="M53 70L42 51 34 56M64 76L58 95 48 94M98 61L93 47 85 50M107 69L116 85 126 83" stroke="#678566" stroke-width="7" fill="none"/><path d="M51 67L109 57 127 51" stroke="#c3c894" stroke-width="3" fill="none"/><circle cx="131" cy="55" r="2" fill="#233d30"/>
 {:else if group==='bird'}
  <path d="M28 99L128 76" stroke="#5c5944" stroke-width="5"/><path d="M79 74L78 90M91 70L94 87" stroke="#b99057" stroke-width="3"/>
  <path d="M55 77L35 91 52 58Q61 48 85 40Q84 19 103 22Q119 24 116 39L128 47 115 48Q110 64 94 75L73 82Z" fill="#416570"/><path d="M59 61Q79 47 97 47Q96 71 67 78Z" fill="#b59563"/><path d="M95 43Q113 51 108 62L94 75Q82 70 87 56Z" fill="#e3c89b"/><path d="M61 63L86 56M61 69L82 63M63 74L79 70" stroke="#5f7268" stroke-width="2"/><path d="M116 39L129 47 116 47" fill="#cfab68"/><circle cx="107" cy="33" r="2" fill="#f3e4bb"/><circle cx="107" cy="33" r="1" fill="#243e35"/>
 {:else if group==='primate'}
  <path d="M24 103L145 96" stroke="#70654a" stroke-width="6"/><path d="M65 79Q27 105 32 70Q36 57 45 67" stroke="#585346" stroke-width="9" fill="none" stroke-linecap="round"/>
  <path d="M67 48Q56 72 58 91L47 101H72L78 83 96 95 105 98 111 90 94 77 89 54Z" fill="#716c57"/><path d="M77 48L94 71 119 70" fill="none" stroke="#595c50" stroke-width="10" stroke-linecap="round"/><ellipse cx="78" cy="35" rx="20" ry="21" fill="#635b49"/><ellipse cx="78" cy="41" rx="15" ry="15" fill="#d8be99"/><path d="M66 30Q77 37 89 30L87 48 78 53 68 48Z" fill="#e4cfb0"/><circle cx="70" cy="37" r="2" fill="#3a4238"/><circle cx="85" cy="37" r="2" fill="#3a4238"/><path d="M74 45H81" stroke="#8a735e" stroke-width="2"/>
 {:else if porcupine}
  <path d="M41 77L35 33 48 58 51 25 62 51 72 22 78 51 95 29 93 57 114 44 108 66 130 58 122 80Z" fill="#efe4c2" stroke="#4e574b" stroke-width="1.5"/>
  <path d="M41 80Q49 42 84 58L106 72 125 77 129 87 100 89 89 99 81 97 83 87 57 91 51 102 43 100Z" fill="#56594c"/><path d="M51 68L61 83M63 61L72 82M75 60L84 80M87 65L95 81" stroke="#a0a289" stroke-width="3"/><circle cx="118" cy="81" r="1.5" fill="#f2e2be"/>
 {:else if elephant}
  <path d="M31 61Q34 35 74 43L96 43Q120 31 130 53L137 83 129 92 120 87 119 62 110 66 109 100H96L91 77 60 76 56 100H42L40 75Z" fill="#879387"/><path d="M100 47Q80 43 83 62Q91 84 108 65Z" fill="#acb3a0"/><path d="M117 66L127 71 116 72" fill="#f3e4bf"/><circle cx="120" cy="51" r="2" fill="#344c40"/>
 {:else if group==='bear'}
  <path d="M31 72Q24 44 64 45L88 50 99 39 117 43 129 64 116 74 111 97H96L93 78 64 78 58 100H42L44 79Z" fill="#76644d"/><circle cx="102" cy="41" r="7" fill="#665940"/><path d="M33 64Q49 47 66 48L88 54 82 67 63 66 50 81 40 82Z" fill="#91805f"/><path d="M113 61L130 63 127 70 115 70Z" fill="#b4a080"/><circle cx="116" cy="54" r="1.5" fill="#253c32"/>
 {:else if group==='predator'}
  <path d="M38 72Q13 69 19 49" fill="none" stroke="#ad8653" stroke-width="7" stroke-linecap="round"/><path d="M36 67Q40 48 81 58L96 55 104 42 124 46 130 61 117 71 113 96H104L103 74 79 76 68 94H58L61 74 47 79 43 99H33Z" fill="#c3985c"/><path d="M45 58L52 76M60 56L65 70M74 58L78 72M103 45L109 58M120 48L117 58" stroke="#555447" stroke-width="4"/><path d="M106 66L125 64 116 72 110 89 105 88Z" fill="#e6d5ae"/><path d="M104 45L103 35 111 42M122 47L129 40 128 53" fill="#645d48"/><circle cx="121" cy="56" r="1.5" fill="#264337"/>
 {:else}
  <path d="M34 71Q27 57 25 48" stroke="#766c4b" stroke-width="4" fill="none"/><path d="M37 65Q43 46 79 57L96 54 108 33 125 42 128 53 113 60 106 92H99L96 72 71 76 61 99H54L56 74 45 78 42 99H34Z" fill="#b09460"/><path d="M106 38L99 14M102 24L110 13M117 39L126 14M123 24L132 21" fill="none" stroke="#514e3a" stroke-width="3"/><path d="M63 69Q84 70 99 59L94 73 72 78Z" fill="#dfcf9f"/><path d="M111 57L107 83M39 88L37 99M58 91L56 100M102 87L102 98" stroke="#5f5d45" stroke-width="3"/><circle cx="120" cy="45" r="2" fill="#2d4334"/>
 {/if}
 {#if !sea}<g stroke="#526c4d" stroke-width="1.5" fill="none"><path d="M7 110L3 96M7 110L14 98M146 110L151 96M147 110L141 94M23 110L28 101"/></g>{/if}
</svg>
{/if}
<style>.card-art{display:block;width:100%;height:100%}</style>

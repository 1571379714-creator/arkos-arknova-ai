<script lang="ts">
 export let name = '';
 export let tags: string[] = [];
 export let kind = 'sponsor';

 // Deterministic subject selection from card meaning; never card IDs or hashes.
 const animalGroups = ['bird', 'primate', 'herbivore', 'predator', 'reptile', 'sea_animal', 'bear', 'pet'];
 function subject(text: string, icons: string[]) {
  if (/BIRD|VULTURE|OWL|PENGUIN|SEABIRD|鸟|秃鹫|企鹅/.test(text)) return 'bird';
  if (/PRIMATE|GORILLA|MONKEY|BABOON|灵长|猩猩|猴|狒狒/.test(text)) return 'primate';
  if (/REPTILE|LIZARD|TURTLE|爬行|蜥蜴|海龟/.test(text)) return 'reptile';
  if (/SEA ANIMAL|MARINE|AQUARI|ORCA|TUNNEL|海洋|水族|虎鲸|海底/.test(text)) return 'sea_animal';
  if (/BEAR|北极熊/.test(text)) return 'bear';
  if (/PREDATOR|LION|HYENA|CAT|食肉|狮子|鬣狗|猫/.test(text)) return 'predator';
  if (/HERBIVORE|ELEPHANT|OKAPI|FARM|MEERKAT|HORSE|食草|大象|霍加狓|农牧|狐獴|马/.test(text)) return 'herbivore';
  return icons.find(t => animalGroups.includes(t)) || '';
 }
 function classify(text: string, icons: string[], type: string) {
  if (type === 'endgame') {
   if (/LARGE ANIMAL|SMALL ANIMAL|大型动物|小型动物/.test(text)) return 'size';
   if (/RESEARCH|科研/.test(text)) return 'research';
   if (/ARCHITECTURAL|DESIGNER|建筑|时尚/.test(text)) return 'construction';
   if (/CONSERVATION|保护/.test(text)) return 'management';
   if (/SPONSORED|慈善/.test(text)) return 'finance';
   if (/DIVERSE|SPECIES|物种/.test(text)) return 'diversity';
   if (/CLIMBING|岩石/.test(text)) return 'geology';
   if (/AQUATIC|水生态/.test(text)) return 'aquatic';
   if (/NATURALIST|HABITAT|自然|栖息/.test(text)) return 'habitat';
   if (/FAVORITE|CATERED|ACCESSIBLE|人气|野餐|无障碍/.test(text)) return 'visitor';
   return 'cooperation';
  }
  if (/project/i.test(type)) {
   if (/BREEDING|繁育|育种/.test(text)) return 'breeding';
   if (/MANAGEMENT|管理/.test(text)) return 'management';
   if (/NATIONAL PARK|SAVANNA|MOUNTAIN RANGE|BAMBOO FOREST|SEA CAVE|JUNGLE|国家公园|草原|山脉|竹林|海蚀洞|丛林|放归/.test(text)) return 'release';
   if (/DIVERSITY|多元|多样/.test(text)) return 'diversity';
   if (/^(AFRICA|AMERICAS|AUSTRALIA|ASIA|EUROPE|非洲|美洲|澳洲|亚洲|欧洲)$/.test(text)) return 'continent';
   if (/AQUATIC|水生态/.test(text)) return 'aquatic';
   if (/GEOLOGICAL|地质/.test(text)) return 'geology';
   if (/RESEARCH|科研/.test(text)) return 'research';
   if (/SMALL ANIMALS|LARGE ANIMALS|小型动物|大型动物/.test(text)) return 'size';
   return subject(text, icons) ? 'taxon' : 'management';
  }
  if (/GARDENER|园林|园艺/.test(text)) return 'garden';
  if (/SPOKESPERSON|VETERINARIAN|EXPERT|COMMUNICATOR|ENGINEER|RESEARCHER|ARCHEOLOGIST|PRIMATOLOGIST|HERPETOLOGIST|ORNITHOLOGIST|HYDROLOGIST|GEOLOGIST|BIOLOGIST|EXPLORER|WHISPERER|发言人|兽医|专家|协调员|工程师|研究员|考古学家|动物学家|鸟类学家|水文学家|地质学家|生物学家|探险家|驯马师/.test(text)) return 'person';
  if (/MEDICAL|QUARANTINE|医学|检疫/.test(text)) return 'medical';
  if (/FIELD RESEARCH|EXPEDITION|MIGRATION RECORDING|野外研究|实地研究|科考|迁徙记录/.test(text)) return 'field';
  if (/LIBRARY|MUSEUM|SCHOOL|PUBLICATION|PATENT|图书馆|博物馆|学校|出版|专利/.test(text)) return 'education';
  if (/CONFERENCE|COOPERATION|会议|合作/.test(text) && !/BREEDING|繁育/.test(text)) return 'cooperation';
  if (/BREEDING|WAZA|繁育|育种|世界动物园协会/.test(text)) return 'breeding';
  if (/EXCAVATION|EXPANSION|RECONSTRUCTION|发掘|扩建|重建/.test(text)) return 'construction';
  if (/LAB|RESEARCH|INSTITUTE|实验|研究|科研/.test(text) || icons.includes('science')) return 'research';
  if (/AQUARIUM|TANK|UNDERWATER|PENGUIN POOL|水族|水下|海底|企鹅馆/.test(text)) return 'aquatic';
  if (/MASCOT|STATUE|吉祥物|雕塑/.test(text)) return 'mascot';
  if (/GRANTS|SPONSORSHIP|FRANCHISE|资助|特许经营/.test(text)) return 'finance';
  if (/PLAYGROUND|ENTRANCE|CABLE CAR|游乐|乐园|边门|索道/.test(text)) return 'visitor';
  if (subject(text, icons) || /DEN|HUT|HOUSE|COMPOUND|STABLE|PARK|窝|棚|馆|围场|园/.test(text)) return 'habitat';
  return 'cooperation';
 }
 const colors: Record<string, string> = {
  person:'#bec8b1', medical:'#b9d0c6', field:'#c8c9a2', research:'#c0d1c9',
  education:'#dbcdb0', cooperation:'#d1c4a8', breeding:'#c9d3aa', management:'#b9cdb2',
  release:'#aabf9e', diversity:'#c6d1a8', continent:'#bdced0', taxon:'#c8d2b8',
  aquatic:'#8db7bd', geology:'#cfbfae', size:'#cdd0b0', garden:'#b9c7a0',
  construction:'#d0c0a3', mascot:'#c1c8b1', finance:'#d8c9a4', visitor:'#d5c8aa', habitat:'#acbd9e'
 };
 $: text = name.replaceAll('_', ' ').replace(/\s+/g, ' ').trim().toUpperCase();
 $: project = /project/i.test(kind);
 $: scene = classify(text, tags, kind);
 $: animal = subject(text, tags);
 $: watery = /SEA|AQUATIC|ANGTHONG|水|海|安通/.test(text);
 $: mountains = /MOUNTAIN|YOSEMITE|BAVARIAN|山|优胜|巴伐利亚/.test(text);
 $: veterinarian = /VETERINARIAN|兽医/.test(text);
 $: engineer = /ENGINEER|工程师/.test(text);
 $: archaeologist = /ARCHEOLOGIST|考古/.test(text);
 $: speaker = /SPOKESPERSON|COMMUNICATOR|发言|协调/.test(text);
 $: explorer = /EXPLORER|探险/.test(text);
</script>

<!-- Original editorial vector scenes; no printed artwork, logos or platform assets. -->
<svg viewBox="0 0 160 110" preserveAspectRatio="xMidYMid slice" aria-hidden="true" class="semantic-card-art" data-art-category={scene}>
 <rect width="160" height="110" fill={colors[scene]}/>
 <path d="M0 0H160V15Q91 8 0 23Z" fill="#fff5d8" opacity=".2"/>
 <circle cx="132" cy="25" r="22" fill="#fff5d8" opacity=".2"/>
 <path d="M0 96Q45 80 83 95T160 89V110H0" fill="#576f5d" opacity=".18"/>
 <path d="M8 17V8H20M140 8H152V20M8 92V102H20M140 102H152V92" stroke="#fbf1d6" stroke-width="1" opacity=".65" fill="none"/>
 <ellipse cx="83" cy="95" rx="53" ry="7" fill="#40594e" opacity=".15"/>

 {#if scene === 'person'}
  <path d="M24 92L31 79 48 82 50 96M125 98L132 69 142 78" fill="#7e9870"/>
  <path d="M45 95Q45 69 65 65H86Q106 71 110 95Z" fill="#577c6e"/>
  <path d="M64 67L75 81 87 67 89 95H63Z" fill="#ece2be"/>
  <path d="M68 57V69Q75 76 82 69V57" fill="#ba9170"/>
  <ellipse cx="75" cy="42" rx="19" ry="23" fill="#d2ae83"/>
  <path d="M56 41Q51 18 72 17Q96 13 95 39L87 30Q67 31 57 44" fill="#555b48"/>
  {#if engineer}<path d="M53 34Q54 14 76 14Q95 16 98 35H53" fill="#d5aa5e"/><path d="M49 35H101M73 15V31" stroke="#f6db94" stroke-width="3"/>{/if}
  {#if explorer}<path d="M49 32L58 26 64 12 85 14 94 29 105 34Z" fill="#b09c67"/><path d="M61 24L90 27" stroke="#736a48" stroke-width="4"/>{/if}
  <path d="M62 43Q67 39 70 43M79 43Q84 40 88 43" fill="none" stroke="#495a47" stroke-width="1.5"/>
  <path d="M72 56Q78 59 82 54" fill="none" stroke="#936e59" stroke-width="1.5" stroke-linecap="round"/>
  <path d="M76 45L73 50H78" fill="none" stroke="#ae825f" stroke-width="1"/>
  <path d="M51 81L60 77M96 78L104 83M45 94H112" stroke="#355e55" stroke-width="2" fill="none"/>
  {#if veterinarian}
   <path d="M98 53V69Q98 80 111 80T124 69V58" fill="none" stroke="#3e6865" stroke-width="3"/><circle cx="111" cy="87" r="6" fill="#d9dec9" stroke="#3e6865" stroke-width="2"/>
   <path d="M122 35V49M115 42H129" stroke="#f0ead0" stroke-width="5"/>
  {:else if engineer}
   <path d="M100 80L135 65 146 86 111 101Z" fill="#a2bfbd" stroke="#43696b" stroke-width="1.5"/><path d="M109 82L125 75 135 84 119 91ZM125 75V87" fill="none" stroke="#f2eed7" stroke-width="1.5"/>
  {:else if archaeologist}
   <path d="M115 90L127 57M120 78L111 67 128 65Z" fill="#e4d9b8" stroke="#696f56" stroke-width="2"/><path d="M125 58L130 45" stroke="#906e4a" stroke-width="5" stroke-linecap="round"/>
   <path d="M118 97Q126 83 141 90L146 97" fill="#ad956c"/>
  {:else if speaker}
   <rect x="118" y="40" width="11" height="23" rx="5.5" fill="#446e67"/><path d="M113 54V61Q124 74 136 61V54M124 67V94M113 94H135" fill="none" stroke="#edf0d5" stroke-width="2"/>
  {:else}
   <circle cx="125" cy="69" r="16" fill="#e5dab4" stroke="#56736a" stroke-width="2"/><path d="M125 56L131 75 118 69Z" fill="#c09b60"/><path d="M114 69H117M133 69H136M125 58V61M125 77V80" stroke="#718771" stroke-width="1.5"/>
   <path d="M107 94H143" stroke="#ede9cf" stroke-width="3"/>
  {/if}

 {:else if scene === 'research'}
  <path d="M30 92H132V98H30Z" fill="#4f7165"/><path d="M39 79H68L59 50 57 35H47L46 51Z" fill="#e8e5c9" stroke="#5a8174" stroke-width="2"/>
  <path d="M41 71H64L68 79H39Z" fill="#86b5a3"/><path d="M46 35H59M43 63H50" stroke="#eff5db" stroke-width="2"/>
  <path d="M83 88Q116 87 113 58L96 48" stroke="#527869" stroke-width="9" fill="none"/><path d="M92 47L105 22 116 28 103 53Z" fill="#dde1c7" stroke="#4a7365" stroke-width="2"/>
  <path d="M108 20L119 27M89 67H112M89 86L82 92H120" stroke="#3f665b" stroke-width="4" fill="none" stroke-linecap="round"/><circle cx="108" cy="60" r="5" fill="#d1af6d"/>
  <path d="M25 42L30 39 36 42 36 49 30 52 25 48Z" fill="none" stroke="#618d7b" stroke-width="1.5"/><circle cx="30" cy="44" r="2" fill="#eee9c9"/><circle cx="132" cy="47" r="3" fill="#eef0d6"/><path d="M127 31L135 35 131 40" fill="none" stroke="#729986" stroke-width="1.5"/>

 {:else if scene === 'medical'}
  <path d="M32 94H131" stroke="#537d70" stroke-width="4"/>
  <rect x="34" y="34" width="48" height="57" rx="5" fill="#e7e4c9" stroke="#61877a" stroke-width="2"/>
  <path d="M48 35V28Q58 21 69 28V35" fill="none" stroke="#537d70" stroke-width="4"/>
  <path d="M58 47V71M46 59H70" stroke="#679588" stroke-width="8"/>
  <path d="M96 36H119L115 52V78Q110 95 99 78V52Z" fill="#dce7d5" stroke="#527a70" stroke-width="2"/><path d="M98 62H115V78Q108 89 99 78Z" fill="#90b6a4"/><path d="M95 35H121M102 49H115M107 58H115" stroke="#5c8174" stroke-width="2"/>
  <path d="M126 86L137 75Q145 72 147 80L137 93Q129 99 126 86Z" fill="#e9dbc0" stroke="#739387" stroke-width="1.5"/><path d="M131 83L140 88" stroke="#8eb5a3" stroke-width="3"/>

 {:else if scene === 'field'}
  <path d="M0 69L35 40 53 62 93 35 160 78V110H0" fill="#6c876d" opacity=".55"/>
  <path d="M11 95Q28 57 37 40M21 70L10 59M26 62L41 54" fill="none" stroke="#536f50" stroke-width="3"/>
  <path d="M49 34L99 42 90 94 39 86Z" fill="#ece2bc" stroke="#73846b" stroke-width="2"/><path d="M55 35L45 87" stroke="#ba9b69" stroke-width="4"/>
  <path d="M63 47L87 51M61 55L84 59M58 63L77 66" stroke="#a1ab8c" stroke-width="2"/>
  <path d="M61 82Q52 68 65 67Q81 69 74 82Q66 76 61 82Z" fill="#7e9a72"/><path d="M66 73L64 83" stroke="#42644e" stroke-width="1"/>
  <path d="M105 57L115 57 116 85 101 85Z M124 57H134L139 85H122Z" fill="#56756b" stroke="#3f5e55" stroke-width="2"/><path d="M114 63H126M104 59V52H112V57M127 57V52H134V59" stroke="#d7d5ae" stroke-width="3"/><ellipse cx="109" cy="85" rx="9" ry="5" fill="#b0c6b5"/><ellipse cx="131" cy="85" rx="9" ry="5" fill="#b0c6b5"/>
  <path d="M123 26L129 22 133 27 142 28 134 31 129 36 126 31 117 30Z" fill="#eee2bd"/>

 {:else if scene === 'education'}
  <path d="M24 31H61V73H24Z" fill="#a99e76" opacity=".45"/><path d="M28 47H58M28 62H58" stroke="#727b59" stroke-width="2"/>
  <path d="M32 33V46M39 35V46M46 33V46M52 36V46M33 50V61M42 51V61M52 50V61" stroke="#e5dcba" stroke-width="4"/>
  <path d="M31 76Q52 63 80 73Q106 59 133 74L130 97Q106 83 81 96Q53 83 33 97Z" fill="#4f7566"/>
  <path d="M34 70Q54 57 80 69Q107 56 129 67L126 90Q105 78 81 90Q54 78 37 90Z" fill="#f4e8c5" stroke="#8b8d64" stroke-width="1.5"/>
  <path d="M80 69V90M44 73Q59 66 72 74M43 79Q58 72 72 80M90 72Q108 64 120 70M90 79Q108 71 120 78" stroke="#a6ac88" stroke-width="1.5" fill="none"/>
  <path d="M107 39Q100 32 108 23Q117 15 124 25Q129 34 120 40V46H108Z" fill="#f3df9b" stroke="#9b9466" stroke-width="1.5"/><path d="M109 48H120M112 52H117M96 27L91 25M131 26L138 22M115 13V8" stroke="#9b9466" stroke-width="2"/>

 {:else if scene === 'cooperation'}
  <path d="M27 88Q81 71 135 89L133 99H29Z" fill="#597b69"/><path d="M30 84Q80 69 132 84L132 91Q79 78 30 91Z" fill="#e3d9b4"/>
  <g fill="#628475"><path d="M29 74Q30 54 47 54Q63 58 66 77Z"/><path d="M65 70Q66 46 83 46Q102 49 106 72Z"/><path d="M107 77Q111 55 127 57Q142 62 143 78Z"/></g>
  <g fill="#c8a37a"><circle cx="46" cy="44" r="11"/><circle cx="84" cy="34" r="12"/><circle cx="126" cy="46" r="10"/></g>
  <path d="M35 39Q44 25 57 39M71 30Q84 17 95 30M117 41Q126 32 135 43" stroke="#59664d" stroke-width="5" fill="none"/>
  <path d="M52 17H67Q75 18 74 27L73 35 66 32H56Q48 30 49 24Q49 19 52 17Z" fill="#f0e5c2"/>
  <path d="M78 78L94 75 105 82 91 85Z" fill="#fbefcc"/><path d="M76 79L88 81M115 87H123" stroke="#a69e70" stroke-width="2"/>

 {:else if scene === 'breeding'}
  <path d="M25 91Q48 52 81 75Q111 48 138 89" fill="none" stroke="#789568" stroke-width="3"/>
  <path d="M38 80Q79 104 123 79L117 94Q80 113 43 95Z" fill="#8a8560"/><path d="M41 85Q80 106 119 85M42 91L118 91M53 82L111 98M66 82L102 100" stroke="#cbb783" stroke-width="2" fill="none"/>
  {#if animal === 'bird' || !animal}
   <ellipse cx="72" cy="74" rx="12" ry="16" fill="#f4e6bd" transform="rotate(-18 72 74)"/><ellipse cx="92" cy="76" rx="10" ry="14" fill="#e4d3a7" transform="rotate(16 92 76)"/><path d="M88 71L91 74 95 72" stroke="#acaf83" fill="none"/>
  {:else}
   <path d="M58 83Q50 65 62 53Q77 42 91 55Q109 55 109 75L99 87H70Z" fill="#e9ddba"/><path d="M62 56L58 43 72 51M91 54L104 46 100 64" fill="#d0bf92"/><circle cx="74" cy="67" r="2" fill="#56735b"/><circle cx="93" cy="67" r="2" fill="#56735b"/><path d="M80 74H86L83 78Z" fill="#997d5b"/>
  {/if}
  <path d="M112 26Q129 25 134 14Q145 36 128 45L117 43Z" fill="#6c9875"/><path d="M119 48L135 22" stroke="#e2e8be" stroke-width="1.5"/><path d="M30 36L38 23 46 36 44 49 38 54 32 49Z" fill="#e3dcb0" stroke="#73956b" stroke-width="1.5"/><path d="M35 38L38 43 42 34" stroke="#77996f" fill="none" stroke-width="2"/>

 {:else if scene === 'management'}
  <path d="M43 19H113L116 96H41Z" fill="#e8e3c2" stroke="#5d826c" stroke-width="2"/><rect x="65" y="16" width="26" height="9" rx="3" fill="#60806a"/>
  <path d="M56 36H94M56 42H83M57 58H69M57 70H69M57 83H69" stroke="#a5b193" stroke-width="2"/>
  <path d="M88 47L111 54V73Q109 88 93 94Q77 88 77 75V55Z" fill="#608a71" stroke="#e5dfb4" stroke-width="2"/>
  <path d="M92 80Q85 60 99 58Q108 69 92 80Z" fill="#cddab0"/><path d="M90 84L99 64" stroke="#eaf0cf" stroke-width="1.5"/><path d="M53 56L56 59 61 52M53 69L56 72 61 65M53 81L56 84 61 78" fill="none" stroke="#6e9676" stroke-width="1.5"/>
  <path d="M29 98L24 77M25 84L17 77M27 89L34 80M128 97L138 72M133 86L145 81" fill="none" stroke="#6c8b62" stroke-width="2"/>

 {:else if scene === 'release'}
  <circle cx="121" cy="29" r="14" fill="#f0dfac"/>
  {#if watery}
   <path d="M0 71Q32 51 57 65T112 60T160 70V110H0" fill="#729b8c"/><path d="M0 85Q34 73 64 83T125 79T160 86" fill="none" stroke="#c2d3ab" stroke-width="3"/>
   <path d="M29 98L33 55 57 30 65 66 58 100Z" fill="#657c63"/><path d="M33 98L52 71 68 95" fill="#9ea879"/>
  {:else}
   <path d="M0 68L34 36 58 65 87 32 119 60 147 38 160 53V110H0" fill="#75916f"/>
   {#if mountains}<path d="M21 48L34 36 43 47 37 46 33 51 29 45M76 45L87 32 99 46 88 42 83 47Z" fill="#e2e2bb"/>{/if}
   <path d="M0 86Q35 61 69 76T160 71V110H0" fill="#526f55"/><path d="M59 110Q111 90 91 70L83 68Q95 85 27 110" fill="#c5ba88"/>
   {#if /SAVANNA|SERENGETI|草原|塞伦/.test(text)}
    <path d="M24 88V51L11 41M24 58L41 45M134 91V55L121 46M134 64L148 52" fill="none" stroke="#58724f" stroke-width="3"/><path d="M6 45Q6 27 27 30Q48 29 48 47ZM115 51Q117 36 136 38Q154 40 155 54Z" fill="#557954"/>
   {:else if /BAMBOO|竹/.test(text)}
    <path d="M20 91V28M31 90V19M135 93V27M145 94V38" stroke="#4e7956" stroke-width="4"/><path d="M17 52H23M28 44H34M132 63H138M142 68H148M19 38L9 30M32 35L45 28M133 40L121 31M144 55L155 46" stroke="#b4c391" stroke-width="2"/>
   {:else}
    <path d="M21 84V40M8 62L21 47 35 65M8 75L21 58 37 78M137 89V51M125 72L138 56 151 75" fill="#446951" stroke="#446951" stroke-width="2"/>
   {/if}
  {/if}
  <path d="M40 95V72M45 95V71M39 73Q52 55 64 73V95" fill="none" stroke="#dccba0" stroke-width="3"/>
  <path d="M79 74Q85 68 94 72L98 66 107 70 106 76 101 77 100 89H96L95 78 87 79 84 91H80L81 78Z" fill="#e1d1a1"/>
  <path d="M112 61L126 57 133 60 126 64 124 68 121 63Z" fill="#ebdfb8"/>

 {:else if scene === 'diversity'}
  <path d="M25 78L43 38 68 78Z" fill="#889778"/><path d="M32 63L43 38 56 62 45 55 40 59Z" fill="#e8e4bc"/>
  <path d="M61 76V30M45 58Q45 35 60 35Q79 34 80 57Z" fill="#5e8865" stroke="#5e8865" stroke-width="3"/>
  <path d="M81 79Q91 60 113 77T151 75V94H77Z" fill="#75a39a"/><path d="M84 83Q101 75 115 84T150 82" stroke="#d8e1be" fill="none" stroke-width="2"/>
  <path d="M26 88Q40 76 50 89M56 92Q70 82 81 91" fill="none" stroke="#a39669" stroke-width="5"/>
  <path d="M97 30L104 24 109 31 118 32 110 36 105 43 102 36 92 34Z" fill="#f1e3b7"/><path d="M126 69V48M127 58L119 52M126 53L134 44" fill="none" stroke="#648465" stroke-width="2"/>
  <circle cx="136" cy="37" r="10" fill="#ecd49a"/>

 {:else if scene === 'continent'}
  <circle cx="80" cy="53" r="35" fill="#88b1ae" stroke="#e3e6c1" stroke-width="2"/>
  <ellipse cx="80" cy="53" rx="18" ry="35" fill="none" stroke="#c1d1b4" stroke-width="1"/><path d="M46 53H114M52 34Q80 42 108 34M51 71Q80 62 109 71M80 18V88" fill="none" stroke="#c1d1b4" stroke-width="1"/>
  {#if /AFRICA|非洲/.test(text)}<path d="M72 39L88 40 94 51 86 61 82 76 75 68 74 59 67 50Z" fill="#ece0a9"/>
  {:else if /AMERICAS|美洲/.test(text)}<path d="M54 31L68 26 76 32 67 42 62 44 67 55 77 57 76 66 70 78 67 70 66 60 58 52 59 42 53 39Z" fill="#ece0a9"/>
  {:else if /AUSTRALIA|澳洲/.test(text)}<path d="M90 61L102 56 110 65 107 74 97 77 88 69Z" fill="#ece0a9"/>
  {:else if /EUROPE|欧洲/.test(text)}<path d="M74 36L82 28 89 29 88 39 83 43 76 41 69 45 68 38Z" fill="#ece0a9"/>
  {:else}<path d="M86 30L103 29 111 40 109 47 97 48 94 57 87 54 81 41 74 39 80 34Z" fill="#ece0a9"/>{/if}
  <path d="M49 92Q80 104 112 92M38 78Q29 54 40 34M124 78Q135 54 122 32" stroke="#647f68" stroke-width="2.5" fill="none"/><path d="M38 68L28 59M36 52L28 43M42 82L30 77M124 68L134 60M126 52L135 45M119 82L132 78" stroke="#647f68" stroke-width="3" stroke-linecap="round"/>

 {:else if scene === 'taxon' || scene === 'size'}
  <circle cx="80" cy="54" r="36" fill="#ecdfb5" opacity=".65"/>
  <path d="M30 88Q39 78 45 91M117 88Q125 77 137 90" fill="none" stroke="#779469" stroke-width="3"/>
  {#if scene === 'size'}
   <path d="M38 86H123M81 23V86M49 37H115M53 37L42 65H65ZM111 37L96 65H129Z" fill="none" stroke="#557962" stroke-width="2.5"/>
   <ellipse cx="53" cy="60" rx="7" ry="6" fill="#bca570"/><path d="M101 60V46L110 38 121 45V60Z" fill="#bca570"/>
   <path d="M72 94H91" stroke="#557962" stroke-width="4"/>
  {:else if animal === 'bird'}
   <path d="M46 73Q75 27 113 27Q109 57 75 80L51 87Z" fill="#5e8474"/><path d="M50 86L106 36M62 68L83 67M68 59L91 57M76 49L98 47" stroke="#d7d2a1" stroke-width="2" fill="none"/>
  {:else if animal === 'primate'}
   <path d="M59 82V51Q59 45 63 45Q68 45 68 51V39Q69 31 74 37V54 32Q78 24 82 34V54 38Q87 33 90 39V57L96 51Q102 48 103 54L94 79Q92 89 74 88Z" fill="#688b71" stroke="#52715d" stroke-width="1.5"/>
   <path d="M69 64Q78 62 86 68M68 76H86" stroke="#d0d7ac" stroke-width="2" fill="none"/><path d="M37 93L125 80" stroke="#8e8863" stroke-width="4"/>
  {:else if animal === 'reptile'}
   <path d="M43 52L60 31 81 42 103 30 119 51 104 70 82 60 61 73Z" fill="#597f68"/><path d="M49 83L62 65 82 76 101 65 114 84 100 94 82 86 63 95Z" fill="#80a17c"/><path d="M61 38L69 47 63 56M98 39L91 47 99 56" stroke="#c9d3a2" fill="none" stroke-width="2"/>
  {:else if animal === 'sea_animal'}
   <path d="M39 55Q65 30 102 49L120 34 116 56 124 71 103 67Q63 85 39 55Z" fill="#527f80"/><path d="M74 44L85 31 87 46M46 83Q70 72 94 82T130 79" fill="none" stroke="#a8c3ac" stroke-width="3"/><circle cx="50" cy="54" r="2" fill="#ecdfb5"/>
  {:else if animal === 'herbivore'}
   <path d="M66 57L51 39 52 21M53 37L38 31M54 30L66 22M96 57L111 37 109 20M108 36L124 28M109 30L99 23" fill="none" stroke="#5c7e62" stroke-width="4" stroke-linecap="round"/>
   <path d="M61 51L81 58 99 50 98 77 81 94 64 78Z" fill="#a79768"/><path d="M73 79L81 83 90 78" stroke="#eadfba" stroke-width="3" fill="none"/>
  {:else}
   <ellipse cx="80" cy="74" rx="24" ry="18" fill="#6a8b71"/><ellipse cx="55" cy="53" rx="9" ry="12" fill="#6a8b71" transform="rotate(-24 55 53)"/><ellipse cx="72" cy="38" rx="9" ry="12" fill="#6a8b71"/><ellipse cx="93" cy="38" rx="9" ry="12" fill="#6a8b71"/><ellipse cx="110" cy="54" rx="9" ry="12" fill="#6a8b71" transform="rotate(25 110 54)"/><path d="M67 76Q80 63 94 77" fill="none" stroke="#d1d8ab" stroke-width="2"/>
  {/if}

 {:else if scene === 'aquatic'}
  {#if project}
   <path d="M15 79Q39 53 65 71T123 65T148 82V96H14Z" fill="#477c7f"/><path d="M18 82Q42 71 65 81T120 78T146 85" fill="none" stroke="#b7d0b7" stroke-width="2"/>
   <path d="M35 90V42M32 61L20 50M35 58L48 40M126 91V48M126 70L139 58" stroke="#618773" stroke-width="3" fill="none"/><ellipse cx="46" cy="39" rx="5" ry="10" fill="#d7c994"/>
  {:else}
   <path d="M25 90V40Q80 5 138 41V90Z" fill="#d8d4b4" stroke="#5f817c" stroke-width="2"/>
   <path d="M35 85V47Q81 20 129 48V85Z" fill="#548c93"/><path d="M36 74Q62 62 83 74T128 68V85H35" fill="#46757f"/><path d="M31 93H134" stroke="#edf0cf" stroke-width="4"/>
  {/if}
  <path d="M51 59Q70 46 88 57L99 46 98 61 103 70 88 66Q69 77 51 59Z" fill="#d5d9b2"/><circle cx="58" cy="59" r="1.5" fill="#456b67"/><path d="M87 80Q101 73 114 82L123 75 121 89 113 87Q98 95 87 80Z" fill="#96b7a0"/>
  <path d="M45 89V74L40 68M116 89V67L123 60M116 76L109 70" fill="none" stroke="#bdc69a" stroke-width="2"/><circle cx="103" cy="38" r="2" fill="none" stroke="#cde2c7"/><circle cx="109" cy="30" r="3" fill="none" stroke="#cde2c7"/>

 {:else if scene === 'geology'}
  <path d="M24 90L47 69 70 73 83 45 111 49 139 93Z" fill="#8d8b75"/>
  <path d="M48 76L59 34 76 20 89 44 76 87Z" fill="#b9c6ac" stroke="#738a77" stroke-width="1.5"/><path d="M59 34L74 45 76 20M74 45L76 87 89 44M48 76L74 45" stroke="#e3e5bf" stroke-width="1.5" fill="none"/>
  <path d="M86 90L91 59 106 48 117 64 113 93Z" fill="#d0be8f"/><path d="M106 48L102 68 113 93M91 59L102 68 117 64" fill="none" stroke="#e9d9b0" stroke-width="1.5"/>
  <path d="M35 84L52 88M121 83L131 89" stroke="#beb395" stroke-width="3"/>

 {:else if scene === 'garden'}
  <path d="M20 93Q43 81 66 92T113 88T144 95" fill="none" stroke="#5e8662" stroke-width="7"/>
  <path d="M37 86V51M37 64L25 53M39 73L53 56M100 84V36M100 56L84 44M101 67L115 52" fill="none" stroke="#66895e" stroke-width="3"/>
  <g fill="#819b67"><ellipse cx="25" cy="51" rx="10" ry="5" transform="rotate(35 25 51)"/><ellipse cx="51" cy="57" rx="12" ry="5" transform="rotate(-35 51 57)"/><ellipse cx="83" cy="43" rx="12" ry="6" transform="rotate(32 83 43)"/><ellipse cx="115" cy="51" rx="12" ry="6" transform="rotate(-35 115 51)"/></g>
  <path d="M48 96L71 38M67 46L79 17M74 21L84 25M67 42L81 46 76 64 61 58Z" fill="#ced9b8" stroke="#667e63" stroke-width="2"/><path d="M65 97L72 91 68 80 58 87Z" fill="#b9a376"/>
  <path d="M117 98V89L140 89V98" stroke="#a4aa79" stroke-width="4"/><g fill="#ddd199"><circle cx="125" cy="80" r="6"/><circle cx="135" cy="76" r="6"/></g>

 {:else if scene === 'construction'}
  <path d="M20 89H141V97H20Z" fill="#a68f67"/>
  <path d="M38 87V33H117M37 33L64 15 87 33M43 24V87M110 33V59" fill="none" stroke="#647c67" stroke-width="3"/><path d="M105 59H116L121 75H103Z" fill="#d4b775" stroke="#708167" stroke-width="1.5"/>
  <path d="M54 88V73H70V88M73 88V64H90V88M93 88V77H110V88" fill="#ded4ad" stroke="#927f5e" stroke-width="1.5"/><path d="M52 88H114M71 73V90M91 77V90" stroke="#927f5e" stroke-width="1.5"/>
  <path d="M120 93L132 77 140 93Z" fill="#d7ae67"/><path d="M124 87H137" stroke="#efe7c3" stroke-width="3"/>
  {#if /EXCAVATION|发掘/.test(text)}<path d="M27 75L35 65 41 73 34 83Z" fill="#d9c496"/><path d="M23 85L35 60" stroke="#766b51" stroke-width="3"/>{/if}

 {:else if scene === 'mascot'}
  <path d="M54 80H108V96H54Z M49 96H112V101H49Z" fill="#a3ad92"/><path d="M60 83H102V91H60" stroke="#dbe0bd" fill="none"/>
  <path d="M62 67Q51 55 63 38L63 28 73 34 88 31 98 26 101 39Q113 49 101 63L98 82H71Z" fill="#829787" stroke="#657d6d" stroke-width="2"/>
  <path d="M72 45Q81 39 96 44M69 63Q85 73 101 61" fill="none" stroke="#bfc9ac" stroke-width="2"/><circle cx="75" cy="49" r="2" fill="#4d6b5d"/><circle cx="95" cy="48" r="2" fill="#4d6b5d"/><path d="M82 55L87 59 91 54Z" fill="#4d6b5d"/>
  <path d="M129 83V43M118 54L130 39 140 54M23 93L27 66 17 74" stroke="#6c8a67" stroke-width="3" fill="none"/>

 {:else if scene === 'finance'}
  <path d="M32 28L85 20 101 90 43 98Z" fill="#ece2ba" stroke="#a29870" stroke-width="1.5"/><path d="M45 38L73 34M47 47L81 41M49 55L72 50" stroke="#a9ae87" stroke-width="2"/>
  <path d="M69 69L72 91 81 86 88 90 83 68" fill="#718f72"/><circle cx="76" cy="67" r="13" fill="#c7ad6b" stroke="#eee0b2" stroke-width="2"/><path d="M76 59L80 65 86 67 80 70 76 76 72 70 66 67 72 65Z" fill="#e8d9a2"/>
  <g stroke="#a48d56" stroke-width="1.5"><ellipse cx="112" cy="87" rx="16" ry="7" fill="#c7ad6b"/><path d="M96 80V87Q112 97 128 87V80" fill="#cdb572"/><ellipse cx="112" cy="80" rx="16" ry="7" fill="#ead399"/><path d="M97 73V79Q111 89 127 79V73" fill="#c7ad6b"/><ellipse cx="112" cy="73" rx="15" ry="6" fill="#ead399"/></g><path d="M132 39L137 35 142 39 137 43Z" fill="#f4e5b9"/>

 {:else if scene === 'visitor'}
  {#if /CABLE CAR|索道/.test(text)}
   <path d="M5 26L155 42M17 90V28M143 96V41" stroke="#687b65" stroke-width="3"/><path d="M73 34V51M103 38V55" stroke="#778871" stroke-width="2"/><path d="M61 52H111V83Q86 93 61 81Z" fill="#e8d4a5" stroke="#5d7c6c" stroke-width="2"/><path d="M68 57H84V72H68ZM89 57H105V72H89Z" fill="#739c95"/><path d="M66 78H106" stroke="#9ba283" stroke-width="2"/>
  {:else if /ENTRANCE|边门/.test(text)}
   <path d="M26 96V39H44V96M119 96V39H137V96M31 41Q81 0 131 41" fill="#cfbc93" stroke="#66816b" stroke-width="3"/><path d="M46 94V53M58 94V51M70 94V51M93 94V51M105 94V51M117 94V53M45 64H119" stroke="#5b7d67" stroke-width="2"/><path d="M77 94V60H86V94" fill="#ebdbb0"/>
  {:else if /WATER|水上/.test(text)}
   <ellipse cx="81" cy="89" rx="55" ry="14" fill="#7ca49b"/><path d="M81 83V50M81 62Q51 28 40 67M81 62Q111 28 123 67M81 50Q66 32 61 46M81 50Q98 31 103 46" fill="none" stroke="#e4e5bd" stroke-width="3" stroke-linecap="round"/><path d="M62 88H101L98 94H65Z" fill="#c6b783"/><path d="M36 87Q53 77 66 87T116 85" fill="none" stroke="#c1d8bb" stroke-width="2"/><circle cx="40" cy="75" r="3" fill="#e4e5bd"/><circle cx="123" cy="75" r="3" fill="#e4e5bd"/>
  {:else}
   <path d="M28 91L41 34 55 91M114 91L128 35 143 91M40 35H129" fill="none" stroke="#72866a" stroke-width="4"/><path d="M59 37V69M79 37V69M96 37V67M116 37V67" stroke="#b5a271" stroke-width="2"/><path d="M52 68H85V75H52ZM90 67H122V74H90Z" fill="#d5ae70"/><path d="M20 95H148" stroke="#81936f" stroke-width="3"/><path d="M104 90Q112 79 124 91" fill="none" stroke="#a9b98b" stroke-width="3"/>
  {/if}

 {:else}
  <!-- Habitat structures retain their subject: trees, rocks and an animal sign. -->
  <path d="M16 97V52M17 75L8 65M132 95V37" stroke="#567559" stroke-width="4"/><path d="M6 52Q4 26 24 30Q41 32 33 51Z M116 43Q106 20 132 17Q151 21 150 44Z" fill="#678b68"/>
  <path d="M34 95L43 64 67 56 78 78 100 62 129 95Z" fill="#92977b"/><path d="M44 93Q48 67 61 74Q72 79 70 96Z" fill="#526b58"/><path d="M99 66L107 71 117 88" stroke="#c6c4a0" stroke-width="2" fill="none"/>
  <path d="M74 88V53H106V87" fill="#e4d9ad" stroke="#6f8567" stroke-width="2"/><path d="M81 88V98M101 88V98" stroke="#6f8567" stroke-width="3"/>
  {#if animal === 'bird'}<path d="M81 74Q86 61 98 63L104 68 98 69Q94 80 83 80Z" fill="#668474"/><path d="M85 79V83M93 77V82" stroke="#668474" stroke-width="2"/>
  {:else if animal === 'primate'}<circle cx="90" cy="67" r="7" fill="#6b7f5f"/><path d="M86 73L84 82H99L96 73M85 77Q73 84 81 68" stroke="#6b7f5f" stroke-width="3" fill="none"/>
  {:else if animal === 'reptile'}<path d="M80 77Q94 63 96 72Q89 79 102 78" stroke="#668474" stroke-width="5" fill="none" stroke-linecap="round"/>
  {:else}<path d="M81 76Q81 68 93 72L97 67 102 73 99 77V84H96V78L88 80 85 85H82Z" fill="#668474"/>{/if}
  <path d="M20 99Q38 86 46 97M112 101L120 88 127 97M145 100L154 86" stroke="#6c8b5e" stroke-width="3" fill="none"/>
 {/if}

 {#if project}<path d="M143 9L143 21Q153 19 153 9Z" fill="#577d65" opacity=".75"/><path d="M146 10L150 17M146 17L151 10" stroke="#e8e5c3" stroke-width=".8"/>{/if}
</svg>
<style>.semantic-card-art{display:block;width:100%;height:100%}</style>


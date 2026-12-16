<script lang="ts">
 import {continentColors} from './continent-colors';
 import {materialIcon,materialIconUrl} from "./material-icons";
 export let kind='science';export let size=24;export let framed=true;
 const paths:Record<string,string>={
  africa:'M8 2L16 3 20 8 17 12 15 12 14 17 11 23 8 18 8 13 4 10 2 6Z',
  europe:'M10 2L12 6 16 3 19 7 15 10 21 13 18 16 15 14 12 19 10 15 6 17 3 13 6 10 5 6Z',
  asia:'M2 6L7 3 12 5 18 2 23 6 22 11 18 12 20 16 18 19 15 15 12 18 10 13 5 13 1 10Z',
  americas:'M3 2L12 1 16 5 12 8 10 12 13 14 18 14 20 18 16 22 14 23 13 18 10 16 9 13 6 10 2 8Z',
  australia:'M3 10L8 9 10 4 13 8 18 7 22 11 21 18 16 20 10 17 5 18 1 15ZM20 21L22 21 21 24Z',
  predator:'M3 12Q4 7 13 9L16 6 20 7 23 12 19 14 18 21 15 21 14 15 8 15 6 21 3 21 4 14Q0 13 1 8L3 9Z',
  herbivore:'M3 11Q9 7 14 10L17 7 17 2 19 6 21 3 20 8 24 10 21 13 19 13 19 22 16 22 15 15 8 15 6 22 3 22 4 14 1 12Z',
  primate:'M7 8Q3 9 3 15L1 20 5 21 7 16 9 21 18 21 16 15 19 11 22 13 23 9 19 5 14 7Q17 4 14 1L10 1Q6 3 7 8Z',
  bird:'M7 15Q8 9 13 8Q12 3 16 2 21 2 21 7L24 9 20 10 17 17 10 20 8 23 6 22 8 18Q3 13 1 7Q6 6 11 13Z',
  reptile:'M2 17Q0 9 7 12L17 8Q21 4 24 8L21 12 16 14 8 15Q3 13 5 20L2 20ZM9 12L7 7 10 8 12 12ZM10 15L9 20 13 18ZM17 11L16 6 19 8ZM18 14L21 19 17 18Z',
  bear:'M3 11Q4 5 15 8L18 5 21 7 23 11 21 14 19 14 19 21 15 21 14 16 9 16 7 21 3 21Z',
  pet:'M4 11L8 6 14 7 17 3 19 9 23 11 21 15 17 14 17 22 14 22 12 16 7 16 6 22 3 22Z',
  sea_animal:'M2 12Q9 3 17 10L24 5 21 12 24 19 17 15Q8 22 2 12ZM9 7L12 1 14 8ZM9 17L13 23 15 17Z',
  science:'M8 1H16V4H14V10L21 20Q22 23 18 23H5Q2 23 4 19L10 10V4H8ZM11 13L7 20H17L13 13Z',
  water:'M12 1Q10 6 5 12Q0 21 10 23Q20 25 21 17Q20 12 12 1ZM6 16Q6 20 10 21L7 21Q3 19 6 16Z',
  rock:'M1 20L6 6 11 3 15 8 18 7 24 21Z',
  worker:'M8 9Q3 2 9 1Q15 0 14 6L12 9 15 13 15 19 20 21V24H2V21L6 19V13Z',
  animals:'M12 11Q7 9 4 14L1 21H23L20 14Q17 9 12 11ZM4 5A3 4 0 1 0 4 13A3 4 0 1 0 4 5ZM10 1A3 4 0 1 0 10 9A3 4 0 1 0 10 1ZM17 2A3 4 0 1 0 17 10A3 4 0 1 0 17 2ZM23 7A3 4 0 1 0 23 15A3 4 0 1 0 23 7Z',
  build:'M1 5L6 1 12 6 10 9 23 21 20 24 7 11 4 13 1 10 5 7ZM19 1L23 1 22 5 18 9 15 6Z',
  cards:'M1 2H16V5H4V19H1ZM6 6H21V23H6ZM9 9V13H18V9ZM9 16V18H18V16Z',
  sponsors:'M2 5H22V22H2ZM5 8V10H19V8ZM5 13V19H10V13ZM13 13V15H19V13ZM13 17V19H19V17ZM7 1H17V4H7Z',
  conservation:'M12 1L23 5 21 17 12 24 3 17 1 5ZM11 6V18H14V13Q21 13 19 6Q14 5 13 11Q10 6 6 7Q5 12 11 13Z',
  appeal:'M4 1H20L24 7Q18 12 24 17L20 23H4L0 17Q6 12 0 7ZM10 5L9 10 4 11 8 14 7 20 12 17 17 20 16 14 20 11 15 10 14 5Z',
  reputation:'M12 1L23 12 12 23 1 12ZM12 6L7 12 12 18 17 12Z',
  money:'M12 1A11 11 0 1 0 12 23A11 11 0 1 0 12 1ZM11 5H14V7H18V10H11V11H16Q20 11 19 16L14 18V20H11V18H6V15H14V14H9Q4 14 5 9L11 7Z',
  x:'M5 2L12 9 19 2 23 6 16 13 23 20 19 24 12 17 5 24 1 20 8 13 1 6Z',
  partner:'M1 5L6 2 11 6 8 9 6 7 3 11 10 18 13 16 15 18 12 22 8 21 0 13ZM13 5L18 2 24 6 24 13 21 16 19 14 22 11 18 7 15 10 10 10 8 8Z',
  university:'M12 1L24 8V10H0V8ZM3 12H7V21H3ZM10 12H14V21H10ZM17 12H21V21H17ZM0 23H24V25H0Z',
  coral:'M10 24V15L4 13 1 9 1 5H4V9L8 11 10 9V2H13V10L16 8V3H19V10L13 15V18L18 16 20 12H23L22 19 13 23V24Z',
  wave:'M0 14Q4 6 9 12T18 12T26 12V16Q22 22 17 16T8 16T0 18ZM3 6Q7 1 11 5T19 5L20 8Q16 12 12 8T4 9Z',
  play:'M6 2L23 12 6 23Z',
  ongoing:'M1 13Q1 5 7 5Q11 5 14 11Q18 18 21 14Q25 8 20 7L17 10 15 7Q20 1 24 6Q29 14 22 20Q16 24 11 15Q6 6 4 11Q1 18 7 18L10 15 12 18Q5 26 1 18Z',
  after_action:'M3 3H19V6H6V14H2V5ZM13 12H21V9L27 15 21 21V18H13Z',
  income:'M12 1A10 10 0 1 0 21 17L18 15A7 7 0 1 1 17 7L13 10H24V0L20 4Q17 1 12 1ZM10 7V14H17V11H13V7Z',
  endgame:'M2 2H5V24H2ZM7 2H23V15H7ZM9 4V8H13V4ZM17 4V8H21V4ZM13 8V12H17V8Z',
  condition:'M5 1H19L25 12 19 23H5L-1 12ZM11 5V14H14V5ZM11 17V20H14V17Z',
  enclosure:'M6 1H18L24 12 18 23H6L0 12ZM7 4L3 12 7 20H17L21 12 17 4Z',
  reptile_house:'M1 6L12 1 23 6V24H1ZM4 8V21H20V8ZM5 15Q5 11 9 13L15 11 19 13 16 16 10 16 7 18 5 18ZM9 13L8 10 11 12ZM12 16L14 19 11 18Z',
  large_bird_aviary:'M1 7L12 1 23 7V24H1ZM4 9V21H20V9ZM7 16L10 13 11 9 15 9 17 12 15 13 13 17 9 19 7 19ZM7 15L5 11 10 14Z',
  aquarium:'M1 5H23V24H1ZM4 8V21H20V8ZM5 15Q9 10 14 13L18 10 17 15 18 19 14 17Q9 21 5 15ZM6 3H18V5H6Z',
  petting_zoo:'M1 7L12 1 23 7V24H1ZM4 9V21H20V9ZM6 13L9 10 12 12 16 10 18 14 15 16 14 20 12 20 11 16 8 16 7 20 5 20Z',
  kiosk:'M2 11H22V23H2ZM5 14V20H12V14ZM1 2H23L25 9H-1ZM15 13V23H19V13Z',
  pavilion:'M12 1L25 9H-1ZM3 10H6V20H3ZM18 10H21V20H18ZM0 22H24V25H0Z',
  break:'M1 7H18V19Q10 27 1 19ZM19 8H24V14L19 18V14L22 12V10H19ZM5 0H7V5H5ZM11 1H13V5H11Z',
  flag:'M2 0H5V24H2ZM7 2Q12-1 17 2T24 2V14Q19 17 14 14T7 14Z'
 };
 const colors:Record<string,string>={...continentColors,predator:'#b94055',herbivore:'#639580',primate:'#d9a248',bird:'#63bdd4',reptile:'#8864b1',bear:'#ab8a6e',pet:'#d6af80',sea_animal:'#3c788d',science:'#b0a99b',water:'#849bd3',rock:'#969188'};
 const aliases:Record<string,string>={association:'worker',animal:'animals',research:'science',seaAnimal:'sea_animal',sea:'sea_animal',petting:'pet',hand:'cards',draw:'cards',large_aquarium:'aquarium',small_aquarium:'aquarium',clever_1:'clever',optional_move_action_card:'clever',upgrade_action_card:'upgrade',upgrade_action:'upgrade'};
 $: key=aliases[kind]||kind;
 $: material=materialIcon(key);
 const resourceColors:Record<string,string>={money:'#e6c36b',conservation:'#9dc789',appeal:'#dba697',reputation:'#687b82',x:'#d6bb79',coral:'#e89e91',wave:'#83c6d0',animals:'#d7b460',build:'#97b4a1',cards:'#99c8d5',association:'#a3b5ce',sponsors:'#c3a3c4',income:'#d8c188',endgame:'#c2a588',university:'#c9d4ba',partner:'#c9b6d5'};
</script>
<svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" class="game-icon" data-icon={key} data-atlas={material?.file}>{#if material}<svg x={(32-32*material.width/Math.max(material.width,material.height))/2} y={(32-32*material.height/Math.max(material.width,material.height))/2} width={32*material.width/Math.max(material.width,material.height)} height={32*material.height/Math.max(material.width,material.height)} viewBox={`${material.x} ${material.y} ${material.width} ${material.height}`} preserveAspectRatio="none" style="overflow:hidden"><image href={materialIconUrl(material.file)} width={material.sheetWidth} height={material.sheetHeight} style={material.round?`clip-path:circle(${material.width/2}px at ${material.x+material.width/2}px ${material.y+material.height/2}px)`:undefined}/></svg>{:else}{#if framed}<circle cx="16" cy="17" r="14.6" fill="#293b3540"/><circle cx="16" cy="15.5" r="14.5" fill={colors[key]||resourceColors[key]||'#c8c3a8'} stroke="#42594a" stroke-width=".9"/><path d="M4 14A12 12 0 0 1 27 11" fill="none" stroke="#fff8" stroke-width="1.4"/><circle cx="16" cy="15.5" r="12" stroke="#fff3" fill="none" stroke-width=".7"/>{/if}{#if key==='clever'}<g stroke="#285e72" stroke-linejoin="round"><rect x="18" y="5" width="10" height="17" rx="2" fill="#d9eff4" stroke-width="1.8"/><path d="M21 9H25M21 12H25" stroke-width="1.5"/><path d="M15 12H9V8L2 15 9 22V18H15Z" fill="#287992" stroke="#f4f6de" stroke-width=".7"/><rect x="4" y="24" width="7" height="5" rx="1" fill="#287992" stroke="none"/><path d="M15 26H20M24 26H29" stroke-width="2"/><path d="M7 25H8V28" fill="none" stroke="#fff8e5" stroke-width="1"/></g>{:else if key==='upgrade'}<g stroke-linejoin="round"><rect x="4" y="5" width="12" height="18" rx="2" fill="#c9e5eb" stroke="#4f7985" stroke-width="1.3"/><path d="M9 10V17" stroke="#4f7985" stroke-width="2"/><rect x="15" y="11" width="13" height="18" rx="2" fill="#995889" stroke="#5b355d" stroke-width="1.3"/><path d="M19 16V24M24 16V24" stroke="#fff5d7" stroke-width="2"/><path d="M12 4Q23 0 27 8" fill="none" stroke="#6d3f70" stroke-width="2" stroke-linecap="round"/><path d="M22 8L29 9 28 2" fill="#6d3f70" stroke="#fff2d7" stroke-width=".5"/></g>{:else}<path d={paths[key]||paths.condition} transform="translate(5 4) scale(.85)" fill={['predator','herbivore','reptile','sea_animal','reputation'].includes(key)?'#fff7df':'#304a40'} fill-rule="evenodd"/>{/if}{/if}</svg>
<style>.game-icon{display:block;flex:none}</style>


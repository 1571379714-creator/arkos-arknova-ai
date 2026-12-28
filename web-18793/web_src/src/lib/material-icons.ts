// Coordinates refer to the unmodified, locally bundled reference atlases.
// Keep original pixel proportions; the renderer fits each crop inside its slot.
export type MaterialIcon={file:string;x:number;y:number;width:number;height:number;sheetWidth:number;sheetHeight:number;round?:boolean};
const badge=(column:number,row:number,round=true):MaterialIcon=>({file:'zoo-card-badges.webp',x:column*296,y:row*296,width:296,height:296,sheetWidth:1480,sheetHeight:2072,round});
const icon=(x:number,y:number,width:number,height:number,extended=false):MaterialIcon=>({file:extended?'icons-2.webp':'icons.webp',x,y,width,height,sheetWidth:2048,sheetHeight:1024});
const bonus=(column:number):MaterialIcon=>({file:'zoo-card-bonuses.png',x:column*259,y:0,width:259,height:295,sheetWidth:777,sheetHeight:295});
export const materialIcons:Record<string,MaterialIcon>={
 africa:badge(0,2),americas:badge(1,2),asia:badge(2,2),australia:badge(3,2),europe:badge(4,2),
 primate:badge(0,4),bear:badge(2,4),bird:badge(3,4),predator:badge(4,4),herbivore:badge(0,5),reptile:badge(1,5),pet:badge(2,5),prehistoric:badge(3,5),
 rock:badge(1,6),water:badge(2,6),science:badge(3,3),sea_animal:badge(4,6),partner:badge(1,3),university:badge(3,6),upgrade:badge(4,3),
 animal_size_2:badge(0,6,false),animal_size_4:badge(4,5,false),
 all_animals:icon(1419,26,136,93),all_continents:icon(1110,507,136,93),release_animal:icon(150,496,116,117),
 size_card_2:icon(1339,369,85,116),size_card_3:icon(1433,369,85,116),size_card_4:icon(1528,369,85,116),
 animals_i:badge(0,0),animals_ii:badge(1,0),build_i:badge(2,0),build_ii:badge(3,0),cards_i:badge(4,0),cards_ii:badge(0,1),sponsors_i:badge(1,1),sponsors_ii:badge(2,1),association_i:badge(3,1),association_ii:badge(4,1),
 animals:icon(280,234,118,118),worker:icon(408,234,118,118),association:icon(408,234,118,118),build:icon(536,234,118,118),cards:icon(664,234,118,118),sponsors:icon(792,234,118,118),
 // The atlas money crop is only a blank number background. A standalone
 // money symbol uses GameIcon's drawn coin, including at small UI sizes.
 appeal:icon(920,234,91,118),conservation:icon(1151,234,118,118),reputation:icon(1535,234,118,118),x:icon(1919,234,118,118),
 break:icon(1023,234,118,118),income:icon(949,734,116,83),endgame:icon(1843,369,69.5,117),
 clever:icon(614.5,369.5,85.5,117),multiplier:icon(805,369.5,117,117),determination:icon(710,369.5,85.5,117),snapping:icon(1059.5,369.5,85.5,117),
 enclosure:icon(244,622.5,115,100),kiosk:icon(10,496.5,130.5,117),pavilion:icon(994,10,130.5,150),
 enclosure_regular:icon(244,622.5,115,100),enclosure_regular_rock:icon(369,622.5,179,100),enclosure_regular_rock_rock:icon(558,622.5,179,100),enclosure_regular_rock_water:icon(747,622.5,179,100),enclosure_regular_water:icon(936,622.5,179,100),enclosure_regular_water_water:icon(1125,622.5,179,100),
 enclosure_forbidden:icon(244,826,115,102),enclosure_forbidden_rock:icon(369,826,179,102),enclosure_forbidden_rock_rock:icon(558,826,179,102),enclosure_forbidden_rock_water:icon(747,826,179,102),enclosure_forbidden_water:icon(936,826,179,102),enclosure_forbidden_water_water:icon(1125,826,179,102),
 money_badge:icon(865,734,74,75),reef_banner:icon(118,10,303,180),seahorse:icon(1322,735,38,59),
 large_bird_aviary:icon(1313.5,622,87.5,101),reptile_house:icon(1543,622,70.5,101),petting_zoo:icon(1411,622,122,101),aquarium:icon(1312,825,92,104,true),
 coral:icon(1406,820,128,110,true),wave:icon(1624,801,308,131,true),flag:icon(624,496.5,115,117),
 venom:icon(146,234,126,126),constriction:icon(1641,10,126,126),hypnosis:icon(1777,10,126,126),pilfering:icon(10,234,126,126),
 hunter:icon(365,496.5,115,117),perception:icon(740,496.5,115,117),pouch:icon(865,496.5,115,117),sunbathing:icon(990,496.5,115,117),
 digging:icon(1260,496.5,115,117,true),shark_attack:icon(1418,496.5,115,117,true),extra_shift:icon(1524,820,96,110,true),
 electrical_enclosure:icon(369,622.5,179,100,true),electrical_rock_enclosure:icon(555,622.5,179,100,true),electrical_water_enclosure:icon(747,622.5,179,100,true),double_electrical_enclosure:icon(936,622.5,179,100,true),
 forbidden_electrical_enclosure:icon(369,822,179,110,true),forbidden_electrical_rock_enclosure:icon(555,822,179,110,true),
 bonus_appeal:bonus(0),bonus_conservation:bonus(1),bonus_reputation:bonus(2)
};
export const materialIconUrl=(file:string)=>'/reference-materials/img/'+file;
export const materialIcon=(kind:string)=>materialIcons[kind]||materialIcons[kind.replaceAll('-','_')];

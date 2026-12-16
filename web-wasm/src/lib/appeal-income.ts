// Same thresholds as game.appealIncome; this is the appeal part of break income.
export const appealIncomeThresholds=[0,1,2,3,4,5,7,9,11,13,15,17,20,23,26,29,32,36,40,44,48,52,56,61,66,71,76,81,86,91,96,102,108];
export function appealIncome(appeal:number){return 5+Math.max(0,appealIncomeThresholds.findLastIndex(n=>appeal>=n))}
export function appealIncomeHint(appeal:number){const income=appealIncome(appeal),next=appealIncomeThresholds.find(n=>n>appeal);return `魅力 ${appeal}：每次休息获得 ${income} 钱币。${next===undefined?'已达魅力收入最高档。':`再获得 ${next-appeal} 魅力（达到 ${next}），收入升至 ${income+1} 钱币。`}不含贩售亭、赞助商及地图收入。`}

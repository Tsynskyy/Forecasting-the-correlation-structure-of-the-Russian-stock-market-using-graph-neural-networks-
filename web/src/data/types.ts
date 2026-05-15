export interface MetaData {
	tickers: string[];
	sectors: Record<string, string>;
	sector_colors: Record<string, string>;
	horizon: number;
	models: string[];
	tgcn_label: string;
	mock: boolean;
}

export type Triu = number[];

export interface PeriodData {
	dates: string[];
	actual: Triu[];
	[model: string]: Triu[] | string[];
}

export interface MetricEntry {
	frob_mean: number;
	mae_mean: number;
}

export interface PredictionsData {
	meta: MetaData;
	calm: PeriodData;
	stress: PeriodData;
	metrics: {
		calm: Record<string, MetricEntry>;
		stress: Record<string, MetricEntry>;
	};
}

export type PeriodKey = 'calm' | 'stress';
export type ViewMode = 'predicted' | 'actual' | 'error';

export function triuToMatrix(triu: Triu, n: number): number[][] {
	const m: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
	let k = 0;
	for (let i = 0; i < n; i++) {
		m[i][i] = 1;
		for (let j = i + 1; j < n; j++) {
			m[i][j] = triu[k];
			m[j][i] = triu[k];
			k++;
		}
	}
	return m;
}

export function errorTriu(pred: Triu, actual: Triu): Triu {
	return pred.map((v, i) => Math.abs(v - actual[i]));
}

export function orderBySector(
	tickers: string[],
	sectors: Record<string, string>,
): string[] {
	const sectorOrder = [
		'Нефть/газ',
		'Металлы',
		'Финансы',
		'IT/ритейл',
		'Телеком',
		'Химия',
		'Прочие',
	];
	return [...tickers].sort((a, b) => {
		const sa = sectorOrder.indexOf(sectors[a] ?? 'Прочие');
		const sb = sectorOrder.indexOf(sectors[b] ?? 'Прочие');
		if (sa !== sb) return sa - sb;
		return a.localeCompare(b);
	});
}


import { ref, computed, shallowRef, watch } from 'vue';
import type { PredictionsData, PeriodKey, ViewMode, Triu } from './types';
import { triuToMatrix, errorTriu } from './types';

export const horizon = ref<5 | 20>(5);
export const period = ref<PeriodKey>('stress');
export const model = ref<string>('TGCN');
export const view = ref<ViewMode>('predicted');
export const dateIdx = ref(0);
export const selectedTicker = ref<string | null>(null);

export const data = shallowRef<PredictionsData | null>(null);
export const loading = ref(false);
export const error = ref<string | null>(null);

function normalizeModelName(d: PredictionsData, from: string, to: string) {
	if (!d || from === to) return;
	if (d.meta.tgcn_label === from) d.meta.tgcn_label = to;
	d.meta.models = d.meta.models.map(m => (m === from ? to : m));
	for (const period of [d.calm, d.stress] as any[]) {
		if (period && from in period) {
			period[to] = period[from];
			delete period[from];
		}
	}
	for (const tag of ['calm', 'stress'] as const) {
		const m = d.metrics?.[tag] as any;
		if (m && from in m) {
			m[to] = m[from];
			delete m[from];
		}
	}
}

function seekLatestDate(d: PredictionsData) {
	const pd = (d as any)[period.value];
	if (!pd?.dates?.length) return;
	dateIdx.value = pd.dates.length - 1;
}

async function load(h: 5 | 20) {
	loading.value = true;
	error.value = null;
	try {
		const base = import.meta.env.BASE_URL ?? '/';
		const r = await fetch(`${base}data/predictions_h${h}.json`);
		if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
		const raw = (await r.json()) as PredictionsData;

		normalizeModelName(raw, "TGCN-D'''", 'TGCN');
		data.value = raw;
		dateIdx.value = 0;
		selectedTicker.value = null;
		seekLatestDate(raw);
	} catch (e: any) {
		error.value = e?.message ?? String(e);
		data.value = null;
	} finally {
		loading.value = false;
	}
}

watch(horizon, h => load(h), { immediate: true });
watch(period, () => {
	dateIdx.value = 0;
});

export const tickers = computed(() => data.value?.meta.tickers ?? []);
const n = computed(() => tickers.value.length);

export const dates = computed<string[]>(() => {
	const d = data.value;
	if (!d) return [];
	return d[period.value]?.dates ?? [];
});
export const numDates = computed(() => dates.value.length);
export const currentDate = computed(() => dates.value[dateIdx.value] ?? '');

export const currentTriu = computed<Triu>(() => {
	const d = data.value;
	if (!d) return [];
	const pd = d[period.value] as any;
	if (!pd) return [];
	const i = dateIdx.value;

	if (view.value === 'actual') return pd.actual?.[i] ?? [];
	if (view.value === 'predicted') return pd[model.value]?.[i] ?? [];

	const p = pd[model.value]?.[i] as Triu | undefined;
	const a = pd.actual?.[i] as Triu | undefined;
	if (!p || !a) return [];
	return errorTriu(p, a);
});

export const currentMatrix = computed<number[][]>(() => {
	const t = currentTriu.value;
	if (!t.length) return [];
	return triuToMatrix(t, n.value);
});

export const availableModels = computed(() => data.value?.meta.models ?? []);


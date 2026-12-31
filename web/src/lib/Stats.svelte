<script>
	let { session } = $props();

	const whole = new Intl.NumberFormat('en', { maximumFractionDigits: 0 });
	const share = (part) => `${((part * 100) / (session.context || 1)).toFixed(1)}%`;
	const stats = $derived(session.stats);
	const parts = $derived([
		['Your messages', stats.asked, 'bg-ember'],
		['Answers', stats.written, 'bg-amber'],
		['Free', stats.free, 'bg-line']
	]);
</script>

<div class="absolute right-5 bottom-full z-10 mb-2 w-84 max-w-[calc(100%-2.5rem)] border border-line bg-side p-4 text-sm tabular-nums" role="dialog" aria-label="Statistics">
	<p class="flex justify-between"><b class="font-semibold">Chat memory</b><span class="text-soft">{whole.format(stats.used)} of {whole.format(session.context)} tokens</span></p>
	<div class="my-3 flex h-2.5 gap-0.5 bg-line">
		{#each parts.slice(0, 2) as [name, size, colour] (name)}
			{#if size}<i class={colour} style:width={share(size)}></i>{/if}
		{/each}
	</div>
	<dl class="grid grid-cols-[auto_1fr_auto_3.5rem] items-center gap-x-2.5 gap-y-1.5">
		{#each parts as [name, size, colour] (name)}
			<i class={['size-2.5', colour]}></i>
			<dt>{name}</dt>
			<dd class="text-soft">{whole.format(size)}</dd>
			<dd class="text-right">{share(size)}</dd>
		{/each}
	</dl>
	<dl class="mt-3 grid grid-cols-[1fr_auto] gap-y-1.5 border-t border-line pt-3">
		<dt>Remembered, not read again</dt>
		<dd>{whole.format(stats.remembered)} tokens</dd>
		<dt>Average wait for the first word</dt>
		<dd>{stats.first.toFixed(2)} s</dd>
		<dt>Average reading speed</dt>
		<dd>{whole.format(stats.reading)} per second</dd>
		<dt>Average writing speed</dt>
		<dd>{stats.writing.toFixed(1)} per second</dd>
	</dl>
</div>

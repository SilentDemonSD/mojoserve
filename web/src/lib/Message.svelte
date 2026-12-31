<script>
	import { Markdown } from './markdown.js';
	import Tool from './Tool.svelte';

	let { session, message, index, timings } = $props();
	let draft = $state(null);
	let copied = $state('');

	const mine = $derived(message.role === 'user');
	const whole = new Intl.NumberFormat('en');
	const short = new Intl.NumberFormat('en', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
	const seconds = (time) => `${time < 995 ? (time / 1000).toFixed(2) : short.format(time / 1000)} s`;

	async function copy(text) {
		try {
			await navigator.clipboard.writeText(text);
			copied = 'Copied';
		} catch {
			copied = 'Copying is blocked here';
		}
		setTimeout(() => (copied = ''), 1500);
	}

	function press(event) {
		const button = event.target.closest('.code button');
		if (button) copy(button.nextElementSibling.textContent);
	}

	function save() {
		const text = draft.trim();
		draft = null;
		if (text) session.edit(index, text);
	}
</script>

<div class={['flex flex-col', mine && 'items-end']}>
	{#if draft !== null}
		<div class="w-full">
			<textarea
				class="field-sizing-content max-h-96 w-full resize-none border border-soft bg-box px-3.5 py-2 outline-none"
				aria-label="Edit message"
				bind:value={draft}
				{@attach (field) => field.focus()}
				onkeydown={(event) => event.key === 'Escape' && (draft = null)}
			></textarea>
			<div class="mt-1.5 flex justify-end gap-2 text-sm">
				<button type="button" class="px-3 py-1.5 hover:bg-box" onclick={() => (draft = null)}>Cancel</button>
				<button type="button" class="bg-linear-100 from-ember to-amber px-3 py-1.5 text-coal" onclick={save}>{mine ? 'Send again' : 'Save'}</button>
			</div>
		</div>
	{:else if mine && !message.content.includes('```')}
		<div class="max-w-[85%] bg-box px-3.5 py-2 whitespace-pre-wrap">{message.content}</div>
	{:else if message.content}
		<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
		<div class={['answer', mine && 'max-w-[85%] bg-box px-3.5 py-2']} onclick={press}>{@html Markdown.html(message.content)}</div>
	{:else if message.busy}
		<span class="inline-flex gap-[5px] py-2" role="status" aria-label="Thinking">
			{#each ['0s', '.15s', '.3s'] as delay (delay)}
				<i class="size-2 animate-beat bg-linear-to-b from-ember to-amber motion-reduce:animate-none" style:animation-delay={delay}></i>
			{/each}
		</span>
	{/if}

	{#if message.error}<p class="text-sm text-hot">{message.error}</p>{/if}

	{#if !message.busy && draft === null}
		<div class={['mt-1 flex flex-wrap items-center gap-x-3 text-[13px] text-soft tabular-nums', mine && 'justify-end']}>
			{#if timings && mine}
				<span title="New tokens read, without the {whole.format(timings.cache_n)} that were remembered">{whole.format(timings.prompt_n)} tokens read</span>
				<span>{seconds(timings.prompt_ms)}</span>
				<span>{short.format(timings.prompt_per_second)} per second</span>
			{:else if timings}
				<span>{whole.format(timings.predicted_n)} tokens</span>
				<span>{seconds(timings.predicted_ms)}</span>
				<span>{short.format(timings.predicted_per_second)} per second</span>
			{/if}
			{#if message.note}<span>{message.note}</span>{/if}
			<div class="flex max-md:-ml-1.5">
				<Tool name="copy" label="Copy" onclick={() => copy(message.content)} />
				<Tool name="edit" label="Edit" onclick={() => (draft = message.content)} />
				{#if !mine}<Tool name="again" label="Answer again" onclick={() => session.answer(index)} />{/if}
				<Tool name="branch" label="Continue in a new chat" onclick={() => session.branch(index)} />
				<Tool name="remove" label="Delete" onclick={() => session.drop(index)} />
			</div>
			<span role="status">{copied}</span>
		</div>
	{/if}
</div>

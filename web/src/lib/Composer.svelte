<script>
	import { tick } from 'svelte';
	import Icon from './Icon.svelte';
	import { Files } from './session.svelte.js';
	import Stats from './Stats.svelte';
	import Tool from './Tool.svelte';

	let { session, sent } = $props();
	let text = $state('');
	let files = $state([]);
	let problem = $state('');
	let stats = $state(false);
	let box = $state();
	let picker = $state();

	const ready = $derived(text.trim() || files.length);
	const fill = $derived(Math.min((session.stats.used * 100) / (session.context || 1), 100));

	$effect(() => {
		session.chosen;
		box?.focus();
	});

	async function attach(list) {
		problem = '';
		for (const file of list) {
			try {
				files.push(await Files.read(file));
			} catch (error) {
				problem = error.message;
			}
		}
		if (picker) picker.value = '';
		box.focus();
	}

	async function submit(event) {
		event?.preventDefault();
		if (session.stop) return session.stop.abort();
		if (!ready) return;
		const parts = files.map(({ name, text }) => `File ${name}:\n\`\`\`\n${text.trim()}\n\`\`\``);
		const content = [text.trim(), ...parts].filter(Boolean).join('\n\n').normalize('NFC');
		text = '';
		files = [];
		stats = false;
		sent();
		session.send(content);
		await tick();
		box.focus();
	}

	function press(event) {
		if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
		event.preventDefault();
		if (!session.stop) submit();
	}
</script>

<svelte:window
	onkeydown={(event) => {
		if (event.key !== 'Escape') return;
		if (stats) stats = false;
		else session.stop?.abort();
	}}
/>

<form
	class="relative mx-auto w-full max-w-195 px-5 pb-4.5"
	onsubmit={submit}
	ondragover={(event) => event.preventDefault()}
	ondrop={(event) => {
		event.preventDefault();
		attach(event.dataTransfer.files);
	}}
>
	{#if stats}<Stats {session} />{/if}
	{#if problem}<p class="pb-2 text-sm text-hot" role="alert">{problem}</p>{/if}
	<div class="border border-line bg-box focus-within:border-soft">
		{#if files.length}
			<div class="flex flex-wrap gap-2 px-2.5 pt-2.5">
				{#each files as file, index (file)}
					<span class="flex items-center border border-line bg-page pl-2.5 text-sm">
						{file.name}
						<Tool name="close" label="Remove {file.name}" onclick={() => files.splice(index, 1)} />
					</span>
				{/each}
			</div>
		{/if}
		<textarea
			class="field-sizing-content block max-h-55 w-full resize-none px-3.5 pt-2.5 pb-1 outline-none"
			rows="1"
			placeholder="Type a message"
			aria-label="Message"
			bind:this={box}
			bind:value={text}
			onkeydown={press}></textarea>
		<div class="flex items-center gap-1 p-1.5">
			<Tool name="file" label="Add text files" onclick={() => picker.click()} />
			<input class="hidden" type="file" multiple bind:this={picker} onchange={() => attach(picker.files)} />
			<span class="ml-auto truncate pr-1 text-sm text-soft">{session.model}</span>
			<button
				type="button"
				class="flex h-8 items-center gap-2 px-2 text-sm text-soft tabular-nums hover:bg-page hover:text-ink"
				aria-expanded={stats}
				title="Chat memory and speed"
				onclick={() => (stats = !stats)}
			>
				<span class="flex h-3.5 w-9 border border-soft p-px" aria-hidden="true"><i class="bg-linear-to-r from-ember to-amber" style:width="{fill}%"></i></span>
				Stats
			</button>
			<button
				class="grid h-8 w-10 flex-none place-items-center bg-linear-100 from-ember to-amber text-coal disabled:bg-line disabled:bg-none disabled:text-soft"
				aria-label={session.stop ? 'Stop' : 'Send'}
				disabled={!session.stop && !ready}><Icon name={session.stop ? 'stop' : 'send'} /></button
			>
		</div>
	</div>
</form>

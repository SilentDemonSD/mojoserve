<script>
	let { session, close } = $props();

	let search = $state('');
	const found = $derived(session.chats.filter((chat) => chat.title.toLowerCase().includes(search.trim().toLowerCase())));
	const field = 'mt-1 block w-full border border-line bg-page px-2 py-1.5 text-ink';

	function pick(id) {
		session.show(id);
		close();
	}
</script>

<aside
	class="flex w-62 flex-none flex-col border-r border-line bg-side px-3 py-4 max-md:fixed max-md:inset-y-0 max-md:left-0 max-md:z-20 max-md:w-3/4"
	aria-label="Chats"
>
	<div class="flex items-center gap-2 px-1.5 pb-3.5 text-lg">
		<svg class="w-5.5" viewBox="8 8 112 112" aria-hidden="true">
			<linearGradient id="heat" x2="0" y2="1"><stop stop-color="#ff2a00" /><stop offset="1" stop-color="#f5930f" /></linearGradient>
			<path
				fill="url(#heat)"
				d="M11 116V12H30L64 72L98 12H117V38H101L64 101L27 44V116ZM101 48h16v16h-16zM101 74h16v16h-16zM101 100h16v16h-16z"
			/>
		</svg>
		MojoServe
	</div>
	<button class="border border-line px-3 py-1.5 text-left hover:bg-box" onclick={() => pick(null)}>New chat</button>
	{#if session.chats.length > 5}
		<input class="mt-2 border border-line bg-page px-3 py-1.5" type="search" placeholder="Search chats" aria-label="Search chats" bind:value={search} />
	{/if}
	<nav class="my-3 flex-1 overflow-auto">
		{#each found as chat (chat.id)}
			<div class={['group flex hover:bg-box', chat.id === session.chosen && 'bg-box shadow-[inset_2px_0_var(--color-hot)]']}>
				<button class="min-w-0 flex-1 truncate p-1.5 text-left" onclick={() => pick(chat.id)}>{chat.title}</button>
				<button
					class="w-9 text-lg text-soft opacity-0 group-hover:opacity-100 focus-visible:opacity-100 max-md:opacity-100"
					aria-label="Delete {chat.title}"
					onclick={() => session.remove(chat.id)}>×</button
				>
			</div>
		{/each}
	</nav>
	<details class="border-t border-line px-1.5 pt-2.5 text-sm" onchange={() => session.keep()}>
		<summary class="cursor-pointer">Settings</summary>
		<label class="mt-2.5 block text-soft">
			Instructions
			<textarea class={field} rows="3" placeholder="How should it answer?" bind:value={session.settings.system}></textarea>
		</label>
		<label class="mt-2.5 block text-soft">
			Creativity, 0 to 2
			<input class={field} type="number" min="0" max="2" step="0.1" bind:value={session.settings.temperature} />
		</label>
		<label class="mt-2.5 block text-soft">
			Word variety, 0 to 1
			<input class={field} type="number" min="0" max="1" step="0.05" bind:value={session.settings.topP} />
		</label>
		<label class="mt-2.5 block text-soft">
			Longest answer, in tokens
			<input class={field} type="number" min="1" placeholder="no limit" bind:value={session.settings.limit} />
		</label>
		<label class="mt-2.5 block text-soft">
			Colours
			<select class={field} bind:value={session.settings.theme}>
				<option value="light dark">Same as this computer</option>
				<option value="light">Light</option>
				<option value="dark">Dark</option>
			</select>
		</label>
		{#if session.chats.length}
			<button class="mt-3 text-hot underline underline-offset-3" onclick={() => confirm('Delete all chats?') && session.clear()}>Delete all chats</button>
		{/if}
	</details>
</aside>

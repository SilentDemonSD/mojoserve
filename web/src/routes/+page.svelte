<script>
	import '../app.css';
	import { onMount } from 'svelte';
	import Composer from '#lib/Composer.svelte';
	import Message from '#lib/Message.svelte';
	import { Session } from '#lib/session.svelte.js';
	import Sidebar from '#lib/Sidebar.svelte';
	import Tool from '#lib/Tool.svelte';

	const session = new Session();
	let menu = $state(true);
	let log = $state();
	let near = true;

	const fold = () => innerWidth < 768 && (menu = false);

	onMount(() => {
		fold();
		session.open();
	});

	$effect(() => {
		document.documentElement.style.colorScheme = session.settings.theme;
	});

	$effect(() => {
		session.chosen;
		near = true;
	});

	$effect(() => {
		session.chat?.messages.at(-1)?.content;
		session.chat?.messages.length;
		if (near && log) log.scrollTop = log.scrollHeight;
	});
</script>

<div class="flex h-dvh bg-page text-ink">
	{#if menu}
		<Sidebar {session} close={fold} />
		<button class="fixed inset-0 z-15 bg-black/50 md:hidden" aria-label="Close menu" onclick={fold}></button>
	{/if}
	<main class={['relative flex min-w-0 flex-1 flex-col', !session.chat && 'justify-center']}>
		<header class={['flex items-center gap-1 px-3 py-2', !session.chat && 'absolute top-0']}>
			<Tool name="menu" label="Show or hide chats" aria-expanded={menu} onclick={() => (menu = !menu)} />
			{#if session.chat}
				<input
					class="min-w-0 flex-1 truncate px-2 py-1 text-sm text-soft focus:text-ink"
					aria-label="Chat name"
					value={session.chat.title}
					onchange={(event) => session.rename(event.target.value)}
				/>
				<Tool name="save" label="Download this chat" onclick={() => session.save()} />
			{/if}
		</header>
		{#if session.chat}
			<div
				class="flex-1 overflow-auto px-5 py-3"
				bind:this={log}
				onscroll={() => (near = log.scrollHeight - log.scrollTop - log.clientHeight < 90)}
			>
				<div class="mx-auto flex max-w-185 flex-col gap-5 wrap-anywhere">
					{#each session.chat.messages as message, index (index)}
						<Message
							{session}
							{message}
							{index}
							timings={message.role === 'user' ? session.chat.messages[index + 1]?.timings : message.timings}
						/>
					{/each}
				</div>
			</div>
		{:else}
			<h1 class="mb-7 text-center text-[34px] leading-tight">What’s on your mind?</h1>
		{/if}
		<Composer {session} sent={() => (near = true)} />
	</main>
</div>

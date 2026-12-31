<script>
	import Icon from './Icon.svelte';

	let { name, label, ...rest } = $props();
</script>

<button type="button" class="grid size-8 place-items-center text-soft hover:bg-box hover:text-ink disabled:opacity-40" title={label} aria-label={label} {...rest}>
	<Icon {name} />
</button>

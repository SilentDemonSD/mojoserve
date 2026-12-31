<script>
	let { name } = $props();

	const shapes = {
		copy: 'M9 9h11v11H9zM5 15H4V4h11v1',
		edit: 'M4 20h4L20 8l-4-4L4 16zM13.5 6.5l4 4',
		again: 'M20 12a8 8 0 1 1-2.3-5.7L20 8.5M20 4v4.5h-4.5',
		branch: 'M6 4v11M6 15a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zM18 4a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zM18 9c0 5-6 4-9.5 8',
		save: 'M12 4v11M7.5 11l4.5 4.5 4.5-4.5M4 20h16',
		remove: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5',
		file: 'M12 5v14M5 12h14',
		menu: 'M4 7h16M4 12h16M4 17h16',
		send: 'M12 19V5M6 11l6-6 6 6',
		stop: 'M7 7h10v10H7z',
		close: 'M6 6l12 12M18 6L6 18'
	};
</script>

<svg class="size-[18px]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true">
	<path d={shapes[name]} />
</svg>

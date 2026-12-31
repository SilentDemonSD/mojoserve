import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'vite';

export default defineConfig({
	plugins: [tailwindcss(), sveltekit({ adapter: adapter(), output: { bundleStrategy: 'inline' } })],
	server: { proxy: { '/v1': 'http://127.0.0.1:8000' } }
});

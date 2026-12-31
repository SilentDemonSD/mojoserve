class Store {
	static read(key, normal) {
		try {
			return JSON.parse(localStorage.getItem(`mojoserve.${key}`)) ?? normal;
		} catch {
			return normal;
		}
	}

	static write(key, value) {
		try {
			localStorage.setItem(`mojoserve.${key}`, JSON.stringify(value));
		} catch {
			return;
		}
	}
}

export class Files {
	static save(name, text) {
		const link = document.createElement('a');
		link.href = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
		link.download = `${name.replace(/[^\p{L}\p{N}]+/gu, '-').slice(0, 40) || 'chat'}.md`;
		link.click();
		setTimeout(() => URL.revokeObjectURL(link.href), 1000);
	}

	static async read(file) {
		if (file.size > 200_000) throw new Error(`${file.name} is larger than 200 KB.`);
		const text = await file.text();
		if (text.includes('\0')) throw new Error(`${file.name} is not a text file.`);
		return { name: file.name, text };
	}
}

export class Session {
	chats = $state([]);
	chosen = $state(null);
	model = $state('Connecting…');
	context = $state(0);
	settings = $state({ system: '', temperature: 0.7, topP: 0.95, limit: null, theme: 'light dark' });
	stop = $state.raw(null);

	chat = $derived(this.chats.find((chat) => chat.id === this.chosen));
	answers = $derived((this.chat?.messages ?? []).filter((item) => item.timings));
	stats = $derived.by(() => {
		const total = (key) => this.answers.reduce((sum, item) => sum + item.timings[key], 0);
		const last = this.answers.at(-1)?.timings;
		const used = last ? last.cache_n + last.prompt_n + last.predicted_n : 0;
		const written = Math.min(total('predicted_n'), used);
		return {
			used,
			written,
			asked: used - written,
			free: Math.max(this.context - used, 0),
			remembered: last?.cache_n ?? 0,
			reading: (total('prompt_n') * 1000) / total('prompt_ms') || 0,
			writing: ((total('predicted_n') - this.answers.length) * 1000) / total('predicted_ms') || 0,
			first: total('prompt_ms') / this.answers.length / 1000 || 0
		};
	});

	async open() {
		this.chats = Store.read('chats', []).filter((chat) => chat.id);
		Object.assign(this.settings, Store.read('settings', {}));
		await this.meet();
	}

	async meet() {
		try {
			const { data } = await (await fetch('/v1/models')).json();
			this.model = data[0].id;
			this.context = data[0].context;
		} catch {
			this.model = 'The server is not answering';
		}
	}

	keep() {
		Store.write('chats', this.chats);
		Store.write('settings', this.settings);
	}

	show(id) {
		this.stop?.abort();
		this.chosen = id;
	}

	start(title, messages) {
		this.chats.unshift({ id: Date.now(), title: title.slice(0, 60), messages });
		this.chosen = this.chats[0].id;
	}

	remove(id) {
		if (id === this.chosen) this.show(null);
		this.chats = this.chats.filter((chat) => chat.id !== id);
		this.keep();
	}

	clear() {
		this.show(null);
		this.chats = [];
		this.keep();
	}

	rename(title) {
		if (title.trim()) this.chat.title = title.trim();
		this.keep();
	}

	branch(index) {
		this.stop?.abort();
		this.start(`${this.chat.title} (copy)`, $state.snapshot(this.chat.messages.slice(0, index + 1)));
		this.keep();
	}

	drop(index) {
		const { messages } = this.chat;
		messages.splice(index, messages[index].role === 'user' && messages[index + 1]?.role === 'assistant' ? 2 : 1);
		if (!messages.length) return this.remove(this.chosen);
		this.keep();
	}

	edit(index, content) {
		const message = this.chat.messages[index];
		message.content = content;
		if (message.role === 'user') return this.answer(index + 1);
		this.keep();
	}

	save() {
		const lines = this.chat.messages.map(({ role, content }) => `## ${role === 'user' ? 'You' : 'Answer'}\n\n${content}\n`);
		Files.save(this.chat.title, `# ${this.chat.title}\n\n${lines.join('\n')}`);
	}

	send(content) {
		if (this.chat) this.chat.messages.push({ role: 'user', content });
		else this.start(content.split('\n')[0], [{ role: 'user', content }]);
		return this.answer(this.chat.messages.length);
	}

	request(messages) {
		const { system, temperature, topP, limit } = this.settings;
		const history = messages.filter((item) => item.content).map(({ role, content }) => ({ role, content }));
		if (system.trim()) history.unshift({ role: 'system', content: system.trim() });
		return JSON.stringify({
			messages: history,
			stream: true,
			stream_options: { include_usage: true },
			temperature: temperature ?? 0.7,
			top_p: topP ?? 0.95,
			...(limit > 0 && { max_tokens: limit })
		});
	}

	async answer(index) {
		this.stop?.abort();
		const { messages } = this.chat;
		messages.length = index;
		const body = this.request(messages);
		messages.push({ role: 'assistant', content: '', busy: true });
		const answer = messages.at(-1);
		const stop = (this.stop = new AbortController());
		try {
			await this.receive(answer, body, stop.signal);
		} catch (error) {
			if (stop.signal.aborted) answer.note = 'Stopped';
			else answer.error = error instanceof TypeError ? 'The server is not answering.' : error.message;
		}
		answer.busy = false;
		if (this.stop === stop) this.stop = null;
		this.keep();
	}

	async receive(answer, body, signal) {
		const headers = { 'Content-Type': 'application/json' };
		const reply = await fetch('/v1/chat/completions', { method: 'POST', headers, body, signal });
		if (!reply.ok) throw new Error((await reply.json()).error.message);
		const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
		let held = '';
		for (;;) {
			const { done, value } = await reader.read();
			if (done) break;
			const lines = (held + value).split('\n');
			held = lines.pop();
			for (const line of lines) {
				if (!line.startsWith('data: {')) continue;
				const data = JSON.parse(line.slice(6));
				answer.timings = data.timings ?? answer.timings;
				answer.content += data.choices[0]?.delta?.content ?? '';
				if (data.choices[0]?.finish_reason === 'length') answer.note = 'Reached the length limit';
			}
		}
		if (!answer.timings) throw new Error('The answer was cut off.');
	}
}

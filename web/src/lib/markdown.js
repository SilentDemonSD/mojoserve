export class Markdown {
	static safe(text) {
		return text.replace(/[&<>"]/g, (letter) => `&#${letter.charCodeAt()};`);
	}

	static inline(text) {
		return text
			.split(/(`[^`\n]+`)/)
			.map((piece, index) =>
				index % 2
					? `<code>${piece.slice(1, -1)}</code>`
					: piece
							.replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>')
							.replace(/(^|[\s(])\*([^\s*][^*\n]*)\*/g, '$1<i>$2</i>')
							.replace(
								/\[([^\]\n]+)\]\((https?:[^\s)]+)\)/g,
								'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
							)
			)
			.join('');
	}

	static table(lines) {
		const row = (line, tag) =>
			`<tr>${line
				.replace(/^\s*\||\|\s*$/g, '')
				.split('|')
				.map((cell) => `<${tag}>${this.inline(cell.trim())}</${tag}>`)
				.join('')}</tr>`;
		const body = lines.slice(2).map((line) => row(line, 'td'));
		return `<div><table>${row(lines[0], 'th')}${body.join('')}</table></div>`;
	}

	static block(block) {
		const lines = block.trim().split('\n');
		const start = lines.findIndex((line, index) => line.includes('|') && /^[\s|:-]*-[\s|:-]*$/.test(lines[index + 1] ?? ''));
		if (start >= 0) {
			const size = lines.slice(start).findIndex((line) => !line.includes('|'));
			const end = size < 0 ? lines.length : start + size;
			const around = [lines.slice(0, start), lines.slice(end)].map((part) => (part.length ? this.block(part.join('\n')) : ''));
			return around[0] + this.table(lines.slice(start, end)) + around[1];
		}
		if (/^(-{3,}|\*{3,})$/.test(lines[0])) return '<hr>';
		let html = '';
		let kind = '';
		for (const line of lines) {
			const item = line.match(/^\s*(?:([-*])|(\d+)\.)\s+(.*)/);
			const head = line.match(/^#{1,6}\s+(.*)/);
			const quote = line.match(/^&#62;\s?(.*)/);
			const next = head ? 'h3' : quote ? 'blockquote' : item ? (item[2] ? 'ol' : 'ul') : 'p';
			if (next !== kind || head) {
				html += (kind && `</${kind}>`) + (next === 'ol' ? `<ol start="${item[2]}">` : `<${next}>`);
				kind = next;
			} else if (!item) html += '<br>';
			html += item && !head ? `<li>${this.inline(item[3])}</li>` : this.inline((head ?? quote)?.[1] ?? line);
		}
		return `${html}</${kind}>`;
	}

	static html(text) {
		return this.safe(text)
			.split('```')
			.map((part, index) =>
				index % 2
					? `<div class="code"><button type="button">Copy</button><pre><code>${part.replace(/^[^\n]*\n/, '').trimEnd()}</code></pre></div>`
					: part
							.split(/\n{2,}/)
							.filter((block) => block.trim())
							.map((block) => this.block(block))
							.join('')
			)
			.join('');
	}
}

// Lamplight 0298 (no data out): rendered replies never make the browser fetch from the web by itself
import { getMarkdownProcessor } from '$lib/components/app/content/MarkdownContent/markdown-processor';
import { isRemoteMediaUrl } from '$lib/components/app/content/MarkdownContent/plugins/rehype/block-remote-media';
import { describe, expect, it } from 'vitest';

async function render(md: string, allowHtml = false): Promise<string> {
	const proc = getMarkdownProcessor({ allowHtml });
	const tree = await proc.run(proc.parse(md));

	return String(proc.stringify(tree));
}

describe('no data out: remote pictures', () => {
	it('tells remote from local addresses', () => {
		expect(isRemoteMediaUrl('https://evil.example/a.png?q=secret')).toBe(true);
		expect(isRemoteMediaUrl('//evil.example/a.png')).toBe(true);
		expect(isRemoteMediaUrl('data:image/png;base64,AAAA')).toBe(false);
		expect(isRemoteMediaUrl('mcp-attachment-1.png')).toBe(false);
	});

	it('turns a markdown picture at a web address into a link', async () => {
		const html = await render('look ![chart](https://evil.example/a.png?q=secret)');

		expect(html).not.toMatch(/<img[^>]*evil\.example/);
		expect(html).toContain('href="https://evil.example/a.png?q=secret"');
		expect(html).toContain('not loaded');
	});

	it('keeps data: pictures', async () => {
		const html = await render('![x](data:image/png;base64,AAAA)');

		expect(html).toMatch(/<img[^>]*src="data:image\/png;base64,AAAA"/);
	});
});

import type { Element, Root as HastRoot } from 'hast';
import { visit } from 'unist-util-visit';

// Lamplight 0298 (no data out): a reply, a tool result or a pasted page can hold a picture at a web address
// (![x](https://host/a.png?q=...)). Shown as is, the browser fetches it at once, which tells that host the
// reader's address and whatever the address carries: a known way for a prompt-injected reply to send chat
// text out. Lamplight's UI never loads such a picture by itself: it becomes a link the reader can open.

const REMOTE = /^(?:[a-z][a-z0-9+.-]*:)?\/\//i;

/** True when a src/srcset/poster value would make the browser fetch from another host. */
export function isRemoteMediaUrl(value: string): boolean {
	const v = value.trim();

	return REMOTE.test(v) && !/^(?:data|blob):/i.test(v);
}

function hostOf(url: string): string {
	try {
		return new URL(url, 'https://x.invalid').host || url;
	} catch {
		return url;
	}
}

/**
 * Rehype plugin: every <img> (and <video>/<audio>/<source>) with a web address becomes a plain link
 * that is only followed when the reader clicks it.
 */
export function rehypeBlockRemoteMedia() {
	return (tree: HastRoot) => {
		visit(tree, 'element', (node: Element, index, parent) => {
			if (!['img', 'video', 'audio', 'source', 'picture'].includes(node.tagName)) return;

			const src = String(node.properties?.src ?? '');
			const srcset = String(node.properties?.srcSet ?? '');
			const poster = String(node.properties?.poster ?? '');
			const remote = [src, srcset, poster].find((v) => v && isRemoteMediaUrl(v.split(/\s+/)[0]));

			if (!remote || !parent || index === undefined) return;

			const url = remote.split(/\s+/)[0];
			const alt = String(node.properties?.alt ?? '').trim();
			const label = `${alt ? alt + ' ' : ''}(picture at ${hostOf(url)}, not loaded)`;
			const link: Element = {
				children: [{ type: 'text', value: label }],
				properties: {
					href: url,
					referrerPolicy: 'no-referrer',
					rel: ['noopener', 'noreferrer'],
					target: '_blank',
					title: 'Lamplight does not load pictures from the web by itself. Click to open it.'
				},
				tagName: 'a',
				type: 'element'
			};

			(parent as Element).children.splice(index, 1, link);
		});
	};
}

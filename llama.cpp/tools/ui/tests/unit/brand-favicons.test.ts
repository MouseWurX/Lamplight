import { APP_ICON_SOURCE, BRAND_FAVICONS, writeBrandFavicons } from '../../scripts/brand-favicons';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

const BRAND_DIR = resolve(process.cwd(), 'src/lib/assets/brand');

describe('writeBrandFavicons', () => {
	let tmpDir: string;

	beforeEach(() => {
		tmpDir = mkdtempSync(join(tmpdir(), 'favicon-'));
	});

	afterEach(() => {
		rmSync(tmpDir, { force: true, recursive: true });
	});

	it('writes the Lamplight logo files unchanged', () => {
		writeBrandFavicons(tmpDir);

		for (const [fileName, source] of Object.entries(BRAND_FAVICONS)) {
			expect(readFileSync(join(tmpDir, fileName), 'utf-8')).toBe(
				readFileSync(join(BRAND_DIR, source), 'utf-8')
			);
		}
	});

	it('gives tabs the small logo and the install icons the one with the light burst', () => {
		expect(BRAND_FAVICONS['favicon.svg']).toBe('lamplight-small.svg');
		expect(BRAND_FAVICONS['favicon-dark.svg']).toBe('lamplight-small.svg');
		expect(BRAND_FAVICONS[APP_ICON_SOURCE]).toBe('lamplight.svg');
	});
});

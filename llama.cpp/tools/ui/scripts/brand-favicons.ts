import { FAVICON_PATHS } from '../src/lib/constants/pwa.constants';
import { copyFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const DEFAULT_OUT_DIR = resolve(HERE, '..', 'static');
const BRAND_DIR = resolve(HERE, '..', 'src', 'lib', 'assets', 'brand');

/** The full logo the install icons and splash screens are made from; removed again after they are made. */
export const APP_ICON_SOURCE = 'favicon-app.svg';

/**
 * The Lamplight logo files the UI's icons come from, keyed by the file they become. Browser tabs get the
 * small logo (no light burst, which turns to specks at 16 px). It reads on light and dark tabs alike.
 */
export const BRAND_FAVICONS = {
	[APP_ICON_SOURCE]: 'lamplight.svg',
	[FAVICON_PATHS.SVG_DARK]: 'lamplight-small.svg',
	[FAVICON_PATHS.SVG_LIGHT]: 'lamplight-small.svg'
} as const;

/**
 * Copy the Lamplight logo files into the static directory, where they are
 * served as they are and feed the PWA asset generator.
 */
export function writeBrandFavicons(outDir: string = DEFAULT_OUT_DIR): void {
	mkdirSync(outDir, { recursive: true });

	for (const [fileName, source] of Object.entries(BRAND_FAVICONS)) {
		copyFileSync(resolve(BRAND_DIR, source), resolve(outDir, fileName));
	}
}

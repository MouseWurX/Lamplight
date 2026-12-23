import { APP_ICON_SOURCE, writeBrandFavicons } from './scripts/brand-favicons';
import {
	PWA_ASSET_GENERATOR,
	PWA_GENERATOR_DEVICES,
	THEME_COLORS
} from './src/lib/constants/pwa.constants';
import { SplashOrientation } from './src/lib/enums/splash.enums';
import {
	combinePresetAndAppleSplashScreens,
	defineConfig,
	minimal2023Preset
} from '@vite-pwa/assets-generator/config';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

writeBrandFavicons();

export default defineConfig({
	headLinkOptions: {
		preset: PWA_ASSET_GENERATOR.LINK_PRESET
	},
	// the install icons and splash screens show the full logo; tabs get the small one (pwa-assets-dark.config.ts)
	images: [`static/${APP_ICON_SOURCE}`],
	preset: combinePresetAndAppleSplashScreens(
		{
			...minimal2023Preset,
			// the logo carries its own margin; favicon.ico is made from the small logo
			transparent: {
				...minimal2023Preset.transparent,
				favicons: [],
				padding: PWA_ASSET_GENERATOR.FAVICON_PADDING
			}
		},
		{
			darkImageResolver: async (imageName: string) => {
				if (imageName.endsWith(APP_ICON_SOURCE)) {
					return readFileSync(resolve('static', APP_ICON_SOURCE));
				}
			},
			darkResizeOptions: {
				background: THEME_COLORS.BACKGROUND_DARK,
				fit: PWA_ASSET_GENERATOR.FIT_MODE
			},
			linkMediaOptions: {
				addMediaScreen: PWA_ASSET_GENERATOR.ADD_MEDIA_SCREEN,
				basePath: PWA_ASSET_GENERATOR.BASE_PATH,
				log: true,
				xhtml: PWA_ASSET_GENERATOR.XHTML
			},
			name: (landscape, size, dark) => {
				const orientation = landscape ? SplashOrientation.LANDSCAPE : SplashOrientation.PORTRAIT;
				const darkPrefix = dark ? PWA_ASSET_GENERATOR.DARK_PREFIX : '';

				return `apple-splash-${orientation}-${darkPrefix}${size.width}x${size.height}.png`;
			},
			padding: PWA_ASSET_GENERATOR.SPLASH_PADDING,
			png: {
				compressionLevel: PWA_ASSET_GENERATOR.PNG_COMPRESSION_LEVEL,
				quality: PWA_ASSET_GENERATOR.PNG_QUALITY
			},
			resizeOptions: {
				background: THEME_COLORS.BACKGROUND_LIGHT,
				fit: PWA_ASSET_GENERATOR.FIT_MODE
			}
		},
		PWA_GENERATOR_DEVICES
	)
});

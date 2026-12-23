import { IMAGE } from '$lib/constants';
import { MimeTypeImage } from '$lib/enums';

// Lamplight 0298 (no data out): upstream loads a HEIC decoder from a public CDN (cdn.jsdelivr.net) the first
// time a HEIC picture is attached. Lamplight's UI fetches nothing from the internet, so HEIC is decoded by the
// browser itself (Safari and other browsers with HEIC support); where the browser can't, the picture is refused
// with a message to save it as JPEG or PNG first.

/**
 * Convert a HEIC/HEIF file to a compressed JPEG data URL with the browser's own decoder
 * @param file - The HEIC/HEIF file to convert
 * @returns Promise resolving to JPEG data URL
 */
export async function heicFileToJpegDataURL(file: File | Blob): Promise<string> {
	let bitmap: ImageBitmap;

	try {
		bitmap = await createImageBitmap(file);
	} catch {
		throw new Error('This browser cannot read HEIC pictures; save it as JPEG or PNG first');
	}

	const canvas = document.createElement('canvas');

	canvas.width = bitmap.width;
	canvas.height = bitmap.height;

	const ctx = canvas.getContext('2d');

	if (!ctx) {
		bitmap.close();

		throw new Error('Failed to get 2D context');
	}

	ctx.drawImage(bitmap, 0, 0);
	bitmap.close();

	return canvas.toDataURL(MimeTypeImage.JPEG, IMAGE.HEIC_JPEG_QUALITY);
}

/**
 * Check if a MIME type represents a HEIC/HEIF image
 * @param mimeType - The MIME type to check
 * @returns True if the MIME type is image/heic or image/heif
 */
export function isHeicMimeType(mimeType: string): boolean {
	const normalized = mimeType.trim().toLowerCase();

	return normalized === MimeTypeImage.HEIC || normalized === MimeTypeImage.HEIF;
}

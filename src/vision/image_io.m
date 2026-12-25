#import "image_io.h"

#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static bool png_has_complete_chunks(const uint8_t *data, size_t len) {
    static const uint8_t png_sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (len < 8 || memcmp(data, png_sig, 8) != 0) {
        return true;
    }
    size_t off = 8;
    while (off + 12 <= len) {
        const uint32_t chunk_len = ((uint32_t)data[off] << 24) |
                                   ((uint32_t)data[off + 1] << 16) |
                                   ((uint32_t)data[off + 2] << 8) |
                                   ((uint32_t)data[off + 3]);
        const uint8_t *ctype = data + off + 4;
        if ((size_t)chunk_len > len - off - 12) {
            return false;
        }
        off += 12 + (size_t)chunk_len;
        if (memcmp(ctype, "IEND", 4) == 0) {
            return true;
        }
    }
    return false;
}

static uint32_t clamp_max_dim(uint32_t max_dim) {
    if (max_dim == 0 || max_dim > REFRACT_IMAGE_DEFAULT_MAX_DIM) {
        return REFRACT_IMAGE_DEFAULT_MAX_DIM;
    }
    return max_dim;
}

static bool dimensions_within_limits(uint64_t width, uint64_t height, uint32_t max_dim) {
    if (width == 0 || height == 0) {
        return false;
    }
    if (width > (uint64_t)max_dim || height > (uint64_t)max_dim) {
        return false;
    }
    if (width > (uint64_t)REFRACT_IMAGE_MAX_PIXELS / height) {
        return false;
    }
    return true;
}

static int read_int_property(CFDictionaryRef dict, CFStringRef key, int fallback) {
    if (dict == NULL || key == NULL) {
        return fallback;
    }
    CFTypeRef val = CFDictionaryGetValue(dict, key);
    if (val == NULL || CFGetTypeID(val) != CFNumberGetTypeID()) {
        return fallback;
    }
    int out = fallback;
    if (!CFNumberGetValue((CFNumberRef)val, kCFNumberIntType, &out)) {
        return fallback;
    }
    return out;
}

static uint64_t read_u64_property(CFDictionaryRef dict, CFStringRef key) {
    if (dict == NULL || key == NULL) {
        return 0;
    }
    CFTypeRef val = CFDictionaryGetValue(dict, key);
    if (val == NULL || CFGetTypeID(val) != CFNumberGetTypeID()) {
        return 0;
    }
    int64_t out = 0;
    if (!CFNumberGetValue((CFNumberRef)val, kCFNumberSInt64Type, &out) || out <= 0) {
        return 0;
    }
    return (uint64_t)out;
}

static RefractImageStatus apply_exif_orientation(
    uint8_t *raw_rgba,
    uint32_t raw_w,
    uint32_t raw_h,
    int orientation,
    RefractDecodedImage *out
) {
    if (orientation <= 1 || orientation > 8) {
        out->rgba_pixels = raw_rgba;
        out->width = raw_w;
        out->height = raw_h;
        return REFRACT_IMG_OK;
    }

    const bool swaps_axes = (orientation >= 5 && orientation <= 8);
    const uint32_t out_w = swaps_axes ? raw_h : raw_w;
    const uint32_t out_h = swaps_axes ? raw_w : raw_h;
    const size_t total_pixels = (size_t)out_w * (size_t)out_h;

    uint8_t *dst = (uint8_t *)malloc(total_pixels * 4u);
    if (dst == NULL) {
        free(raw_rgba);
        return REFRACT_IMG_ERR_OUT_OF_MEMORY;
    }

    const uint32_t *src32 = (const uint32_t *)raw_rgba;
    uint32_t *dst32 = (uint32_t *)dst;

    switch (orientation) {
        case 2: /* Flip horizontal */
            for (uint32_t r = 0; r < raw_h; r++) {
                const uint32_t *srow = src32 + (size_t)r * (size_t)raw_w;
                uint32_t *drow = dst32 + (size_t)r * (size_t)raw_w;
                for (uint32_t c = 0; c < raw_w; c++) {
                    drow[raw_w - 1u - c] = srow[c];
                }
            }
            break;
        case 3: /* Rotate 180 */
            for (uint32_t r = 0; r < raw_h; r++) {
                const uint32_t *srow = src32 + (size_t)r * (size_t)raw_w;
                uint32_t *drow = dst32 + (size_t)(raw_h - 1u - r) * (size_t)raw_w;
                for (uint32_t c = 0; c < raw_w; c++) {
                    drow[raw_w - 1u - c] = srow[c];
                }
            }
            break;
        case 4: /* Flip vertical */
            for (uint32_t r = 0; r < raw_h; r++) {
                memcpy(
                    dst32 + (size_t)(raw_h - 1u - r) * (size_t)raw_w,
                    src32 + (size_t)r * (size_t)raw_w,
                    (size_t)raw_w * 4u
                );
            }
            break;
        case 5: /* Transpose */
            for (uint32_t r = 0; r < raw_h; r++) {
                const uint32_t *srow = src32 + (size_t)r * (size_t)raw_w;
                for (uint32_t c = 0; c < raw_w; c++) {
                    dst32[(size_t)c * (size_t)out_w + (size_t)r] = srow[c];
                }
            }
            break;
        case 6: /* Rotate 90 CW */
            for (uint32_t r = 0; r < raw_h; r++) {
                const uint32_t *srow = src32 + (size_t)r * (size_t)raw_w;
                const size_t dc = (size_t)(raw_h - 1u - r);
                for (uint32_t c = 0; c < raw_w; c++) {
                    dst32[(size_t)c * (size_t)out_w + dc] = srow[c];
                }
            }
            break;
        case 7: /* Transverse */
            for (uint32_t r = 0; r < raw_h; r++) {
                const uint32_t *srow = src32 + (size_t)r * (size_t)raw_w;
                const size_t dc = (size_t)(raw_h - 1u - r);
                for (uint32_t c = 0; c < raw_w; c++) {
                    dst32[(size_t)(raw_w - 1u - c) * (size_t)out_w + dc] = srow[c];
                }
            }
            break;
        case 8: /* Rotate 90 CCW */
            for (uint32_t r = 0; r < raw_h; r++) {
                const uint32_t *srow = src32 + (size_t)r * (size_t)raw_w;
                for (uint32_t c = 0; c < raw_w; c++) {
                    dst32[(size_t)(raw_w - 1u - c) * (size_t)out_w + (size_t)r] = srow[c];
                }
            }
            break;
        default:
            break;
    }

    free(raw_rgba);
    out->rgba_pixels = dst;
    out->width = out_w;
    out->height = out_h;
    return REFRACT_IMG_OK;
}

static RefractImageStatus decode_image_source(
    CGImageSourceRef source,
    uint32_t max_dim,
    RefractDecodedImage *out
) {
    if (source == NULL) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }

    const uint32_t effective_max_dim = clamp_max_dim(max_dim);
    const CGImageSourceStatus src_status = CGImageSourceGetStatus(source);
    if (src_status == kCGImageStatusUnknownType) {
        return REFRACT_IMG_ERR_UNSUPPORTED_FORMAT;
    }
    if (src_status != kCGImageStatusComplete) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }
    if (CGImageSourceGetType(source) == NULL || CGImageSourceGetCount(source) == 0) {
        return REFRACT_IMG_ERR_UNSUPPORTED_FORMAT;
    }

    const CGImageSourceStatus img_status = CGImageSourceGetStatusAtIndex(source, 0);
    if (img_status == kCGImageStatusUnknownType) {
        return REFRACT_IMG_ERR_UNSUPPORTED_FORMAT;
    }
    if (img_status != kCGImageStatusComplete) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }

    int orientation = 1;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(source, 0, NULL);
    if (props != NULL) {
        const uint64_t prop_w = read_u64_property(props, kCGImagePropertyPixelWidth);
        const uint64_t prop_h = read_u64_property(props, kCGImagePropertyPixelHeight);
        if (prop_w > 0 && prop_h > 0 && !dimensions_within_limits(prop_w, prop_h, effective_max_dim)) {
            CFRelease(props);
            return REFRACT_IMG_ERR_DIMENSIONS_EXCEEDED;
        }
        orientation = read_int_property(props, kCGImagePropertyOrientation, 1);
        CFRelease(props);
    }

    CGImageRef cg_img = CGImageSourceCreateImageAtIndex(source, 0, NULL);
    if (cg_img == NULL) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }

    const size_t raw_w_sz = CGImageGetWidth(cg_img);
    const size_t raw_h_sz = CGImageGetHeight(cg_img);
    if (raw_w_sz == 0 || raw_h_sz == 0) {
        CGImageRelease(cg_img);
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }
    if (!dimensions_within_limits((uint64_t)raw_w_sz, (uint64_t)raw_h_sz, effective_max_dim)) {
        CGImageRelease(cg_img);
        return REFRACT_IMG_ERR_DIMENSIONS_EXCEEDED;
    }

    const uint32_t raw_w = (uint32_t)raw_w_sz;
    const uint32_t raw_h = (uint32_t)raw_h_sz;
    const size_t pixel_count = raw_w_sz * raw_h_sz;
    // CGContextDrawImage with kCGBlendModeCopy overwrites every pixel; no zero-fill needed.
    uint8_t *raw_buf = (uint8_t *)malloc(pixel_count * 4u);
    if (raw_buf == NULL) {
        CGImageRelease(cg_img);
        return REFRACT_IMG_ERR_OUT_OF_MEMORY;
    }

    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (srgb == NULL) {
        free(raw_buf);
        CGImageRelease(cg_img);
        return REFRACT_IMG_ERR_OUT_OF_MEMORY;
    }

    const CGBitmapInfo bitmap_info = (CGBitmapInfo)kCGImageAlphaNoneSkipLast | kCGBitmapByteOrder32Big;
    CGContextRef ctx = CGBitmapContextCreate(
        raw_buf,
        raw_w_sz,
        raw_h_sz,
        8u,
        raw_w_sz * 4u,
        srgb,
        bitmap_info
    );
    CGColorSpaceRelease(srgb);
    if (ctx == NULL) {
        free(raw_buf);
        CGImageRelease(cg_img);
        return REFRACT_IMG_ERR_OUT_OF_MEMORY;
    }

    CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, (CGFloat)raw_w_sz, (CGFloat)raw_h_sz), cg_img);

    CGContextRelease(ctx);
    CGImageRelease(cg_img);

    return apply_exif_orientation(raw_buf, raw_w, raw_h, orientation, out);
}

RefractImageStatus refract_image_decode_file(
    const char *path,
    uint32_t max_dim,
    RefractDecodedImage *out
) {
    if (out == NULL) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }
    memset(out, 0, sizeof(*out));
    if (path == NULL || path[0] == '\0') {
        return REFRACT_IMG_ERR_FILE_NOT_FOUND;
    }

    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        return REFRACT_IMG_ERR_FILE_NOT_FOUND;
    }

    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        kCFAllocatorDefault,
        (const UInt8 *)path,
        (CFIndex)strlen(path),
        false
    );
    if (url == NULL) {
        return REFRACT_IMG_ERR_FILE_NOT_FOUND;
    }

    CGImageSourceRef source = CGImageSourceCreateWithURL(url, NULL);
    CFRelease(url);
    if (source == NULL) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }

    const RefractImageStatus status = decode_image_source(source, max_dim, out);
    CFRelease(source);
    return status;
}

RefractImageStatus refract_image_decode_memory(
    const uint8_t *data,
    size_t len,
    uint32_t max_dim,
    RefractDecodedImage *out
) {
    if (out == NULL) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }
    memset(out, 0, sizeof(*out));
    if (data == NULL || len == 0) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }
    if (!png_has_complete_chunks(data, len)) {
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }

    CFDataRef cf_data = CFDataCreateWithBytesNoCopy(
        kCFAllocatorDefault,
        data,
        (CFIndex)len,
        kCFAllocatorNull
    );
    if (cf_data == NULL) {
        return REFRACT_IMG_ERR_OUT_OF_MEMORY;
    }

    CGImageSourceRef source = CGImageSourceCreateWithData(cf_data, NULL);
    if (source == NULL) {
        CFRelease(cf_data);
        return REFRACT_IMG_ERR_CORRUPT_DATA;
    }

    const RefractImageStatus status = decode_image_source(source, max_dim, out);
    CFRelease(source);
    CFRelease(cf_data);
    return status;
}

void refract_image_free(RefractDecodedImage *img) {
    if (img == NULL) {
        return;
    }
    free(img->rgba_pixels);
    img->rgba_pixels = NULL;
    img->width = 0;
    img->height = 0;
}

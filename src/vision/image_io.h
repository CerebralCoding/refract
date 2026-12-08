#ifndef REFRACT_VISION_IMAGE_IO_H
#define REFRACT_VISION_IMAGE_IO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define REFRACT_IMAGE_DEFAULT_MAX_DIM 16384u
#define REFRACT_IMAGE_MAX_PIXELS 67108864u /* 64 megapixels */

typedef enum RefractImageStatus {
    REFRACT_IMG_OK = 0,
    REFRACT_IMG_ERR_FILE_NOT_FOUND = 1,
    REFRACT_IMG_ERR_UNSUPPORTED_FORMAT = 2,
    REFRACT_IMG_ERR_CORRUPT_DATA = 3,
    REFRACT_IMG_ERR_DIMENSIONS_EXCEEDED = 4,
    REFRACT_IMG_ERR_OUT_OF_MEMORY = 5,
} RefractImageStatus;

typedef struct RefractDecodedImage {
    uint8_t *rgba_pixels; /* width * height * 4 bytes, sRGB RGBA8, upright (EXIF applied) */
    uint32_t width;
    uint32_t height;
} RefractDecodedImage;

RefractImageStatus refract_image_decode_file(
    const char *path,
    uint32_t max_dim,
    RefractDecodedImage *out
);

RefractImageStatus refract_image_decode_memory(
    const uint8_t *data,
    size_t len,
    uint32_t max_dim,
    RefractDecodedImage *out
);

void refract_image_free(RefractDecodedImage *img);

#ifdef __cplusplus
}
#endif

#endif

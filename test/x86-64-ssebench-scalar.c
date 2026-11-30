#include <stdint.h>
#include <math.h>
#define BUF 1024
#ifndef ROUNDS
#define ROUNDS 20000
#endif
static float a[BUF], b[BUF], c[BUF];
int main(void) {
  for (int i = 0; i < BUF; i++) { a[i] = (float)(i % 17 + 1) + 0.5f; b[i] = (float)(i % 13 + 2) + 0.25f; }
  for (int r = 0; r < ROUNDS; r++)
    for (int j = 0; j < BUF; j++) {
      float x = a[j] + b[j];
      x = x * a[j];
      x = x / b[j];
      x = sqrtf(x);
      c[j] = x;
    }
  uint64_t s = 0;
  for (int j = 0; j < BUF; j++) s += (uint64_t)(c[j] * 1000.0f);
  return (int)(s & 0xff);
}

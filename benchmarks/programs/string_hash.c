#include <stdio.h>

#define WORDS 60000
#define WORD_SIZE 24

int main(void) {
  unsigned long long hash = 1469598103934665603ULL;
  for (int word = 0; word < WORDS; ++word) {
    for (int index = 0; index < WORD_SIZE; ++index) {
      unsigned char value = (unsigned char)((word * 31 + index * 17 + (word >> index % 7)) % 96 + 32);
      hash ^= value;
      hash *= 1099511628211ULL;
    }
  }
  printf("%llu\n", hash);
  return 0;
}

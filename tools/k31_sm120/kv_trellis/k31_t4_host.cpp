// k31_t4_host.cpp - k31_t4_expand.cuh built by the host compiler: rows from a file, expanded records to a file.
// The expansion's own code (the lane loads, the lane stores, their two-phase order, the in-place layout) runs on a
// CPU and is compared with the numpy reference by test_k31_t4_host.py. Not the GPU's instructions: the same source.
//
//   k31_t4_host ROWS_IN RECORDS_OUT      ROWS_IN: T x 400 bytes; RECORDS_OUT: T x 528 bytes
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "k31_t4_table.h"

#include "k31_t4_expand.cuh"

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s ROWS_IN RECORDS_OUT\n", argv[0]);
    return 2;
  }
  FILE* in = fopen(argv[1], "rb");
  FILE* out = fopen(argv[2], "wb");
  if (!in || !out) {
    perror("open");
    return 2;
  }
  alignas(16) uint8_t record[k31_t4::kRecordBytes];
  uint8_t row[k31_t4::kRowBytes];
  long rows = 0;
  while (fread(row, 1, sizeof(row), in) == sizeof(row)) {
    memset(record, 0xA5, sizeof(record));   // the free part of a record holds anything
    memcpy(record + k31_t4::kLanding, row, k31_t4::kLatentBytes);
    k31_t4::expand_record_host(record, K31_T4_TABLE_INIT, K31_T4_TABLE_SHIFT);
    if (fwrite(record, 1, sizeof(record), out) != sizeof(record)) {
      perror("write");
      return 2;
    }
    ++rows;
  }
  fclose(in);
  if (fclose(out) != 0) {
    perror("close");
    return 2;
  }
  printf("%ld rows expanded, table shift %d\n", rows, (int)K31_T4_TABLE_SHIFT);
  return 0;
}

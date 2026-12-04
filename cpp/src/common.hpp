// C ABI の共通定義。配列はすべて Fortran 順（セル番号 = i + nr*j）で Python と共有する。
#pragma once
#include <cstdint>

#if defined(_WIN32)
#define SN_API extern "C" __declspec(dllexport)
#else
#define SN_API extern "C" __attribute__((visibility("default")))
#endif

using index_t = std::int64_t;

// 戻り値。0 は成功。Python 側で同名の例外へ写す。
enum sn_status : int {
  SN_OK = 0,
  SN_NONFINITE = 1,  // 非有限値（Python の FloatingPointError）
  SN_INVALID = 2,    // 不正な入力（ValueError）
  SN_SOLVER = 3,     // 反復解法が収束しない（RuntimeError）
};

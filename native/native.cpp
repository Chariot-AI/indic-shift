// SPDX-License-Identifier: Apache-2.0
// Exact IndicShift hot paths. Frozen Unicode and mapping data come from the
// already-verified Python Transform; this module has no independent text
// tables.
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
using CP = uint32_t;
constexpr CP MISSING = 0xffffffffu;
constexpr size_t UNICODE_LIMIT = 0x110000;

static void append_cp(std::string &out, CP c) {
  if (c < 0x80)
    out.push_back(char(c));
  else if (c < 0x800) {
    out.push_back(char(0xc0 | (c >> 6)));
    out.push_back(char(0x80 | (c & 63)));
  } else if (c < 0x10000) {
    out.push_back(char(0xe0 | (c >> 12)));
    out.push_back(char(0x80 | ((c >> 6) & 63)));
    out.push_back(char(0x80 | (c & 63)));
  } else {
    out.push_back(char(0xf0 | (c >> 18)));
    out.push_back(char(0x80 | ((c >> 12) & 63)));
    out.push_back(char(0x80 | ((c >> 6) & 63)));
    out.push_back(char(0x80 | (c & 63)));
  }
}

// Strict parser: Python's reference UTF-8 decoder handles malformed input via
// the fallback. Valid Unicode is parsed here without Python allocations.
static bool parse_utf8(const std::string &s, std::vector<CP> &out) {
  out.clear();
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    auto a = static_cast<unsigned char>(s[i++]);
    if (a < 0x80) {
      out.push_back(a);
      continue;
    }
    unsigned n;
    CP c, minimum;
    if (a >= 0xc2 && a <= 0xdf) {
      n = 1;
      c = a & 31;
      minimum = 0x80;
    } else if (a >= 0xe0 && a <= 0xef) {
      n = 2;
      c = a & 15;
      minimum = 0x800;
    } else if (a >= 0xf0 && a <= 0xf4) {
      n = 3;
      c = a & 7;
      minimum = 0x10000;
    } else
      return false;
    if (i + n > s.size())
      return false;
    for (unsigned j = 0; j < n; ++j) {
      auto b = static_cast<unsigned char>(s[i++]);
      if ((b & 0xc0) != 0x80)
        return false;
      c = (c << 6) | (b & 63);
    }
    if (c < minimum || c >= UNICODE_LIMIT || (c >= 0xd800 && c <= 0xdfff))
      return false;
    out.push_back(c);
  }
  return true;
}
static CP one_cp(py::handle s) {
  if (!PyUnicode_Check(s.ptr()) || PyUnicode_GetLength(s.ptr()) != 1)
    throw py::value_error("expected one Unicode code point");
  return static_cast<CP>(PyUnicode_ReadChar(s.ptr(), 0));
}
static std::string cp_label(CP c) {
  const char *hex = "0123456789ABCDEF";
  std::string s;
  do {
    s.push_back(hex[c & 15]);
    c >>= 4;
  } while (c);
  while (s.size() < 4)
    s.push_back('0');
  std::reverse(s.begin(), s.end());
  return "U+" + s;
}
static bool strict_errors(const std::string &errors) {
  if (errors == "strict")
    return true;
  if (errors == "replace")
    return false;
  throw py::value_error("errors must be one of ('strict', 'replace'), not '" +
                        errors + "'");
}
static int configured_threads() {
  const char *p = std::getenv("TOKENIZERS_PARALLELISM");
  if (p) {
    std::string v(p);
    std::transform(v.begin(), v.end(), v.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (v == "false" || v == "0" || v == "off" || v == "no")
      return 1;
  }
  const char *r = std::getenv("RAYON_NUM_THREADS");
  if (r) {
    int n = std::atoi(r);
    if (n > 0)
      return std::min(n, 32);
  }
  return std::max(1, std::min(int(std::thread::hardware_concurrency()), 8));
}
template <class F> static void batch_for(size_t n, size_t bytes, F fn) {
  int threads = configured_threads();
  if (threads <= 1 || n < 8 || bytes < 65536) {
    for (size_t i = 0; i < n; ++i)
      fn(i);
    return;
  }
  threads = std::min(threads, int(n));
  std::vector<std::thread> workers;
  workers.reserve(threads);
  std::exception_ptr error;
  std::mutex mutex;
  auto work = [&](int w) {
    try {
      for (size_t i = w; i < n; i += threads)
        fn(i);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex);
      if (!error)
        error = std::current_exception();
    }
  };
  try {
    for (int w = 1; w < threads; ++w)
      workers.emplace_back(work, w);
    work(0);
  } catch (...) {
    for (auto &t : workers)
      t.join();
    throw;
  }
  for (auto &t : workers)
    t.join();
  if (error)
    std::rethrow_exception(error);
}

struct EncEntry {
  int family = -1;
  CP marker = 0;
  CP atom = 0;
};
struct DecEntry {
  int kind = -1;
  int family = -1;
  CP payload = 0;
};
class NativeTransform;
class NativeWireDecoder {
  std::shared_ptr<NativeTransform> transform;
  std::vector<int> state;
  std::vector<CP> pending;
  bool strict;
  std::mutex feed_mutex;

public:
  NativeWireDecoder(std::shared_ptr<NativeTransform> tr,
                    const std::string &errors);
  std::string process(const std::vector<CP> &text, bool final);
  std::string feed(const std::string &text, bool final);
};

class NativeTransform : public std::enable_shared_from_this<NativeTransform> {
public:
  std::vector<EncEntry> enc;
  std::vector<uint8_t> leading;
  std::vector<DecEntry> dec;
  std::vector<CP> renders;
  std::vector<CP> enc_initial;
  std::vector<int> dec_initial;
  std::array<CP, 16> nibble;
  std::vector<int8_t> nibble_value;
  CP escaped_lo, escaped_hi, escape;
  size_t render_width = 0;
  explicit NativeTransform(py::object tr)
      : enc(UNICODE_LIMIT), leading(UNICODE_LIMIT, 0) {
    escaped_lo = tr.attr("_escaped_lo").cast<CP>();
    escaped_hi = tr.attr("_escaped_hi").cast<CP>();
    escape = one_cp(tr.attr("_escape"));
    if (escaped_hi >= UNICODE_LIMIT || escaped_hi < escaped_lo)
      throw py::value_error("bad escaped range");
    size_t slots = escaped_hi - escaped_lo + 1;
    dec.resize(slots);
    nibble_value.assign(slots, -1);
    py::tuple nibbles = tr.attr("_nibble_chars");
    if (nibbles.size() != 16)
      throw py::value_error("expected 16 nibble symbols");
    for (int i = 0; i < 16; ++i) {
      nibble[i] = one_cp(nibbles[i]);
      if (nibble[i] < escaped_lo || nibble[i] > escaped_hi)
        throw py::value_error("nibble symbol outside escaped range");
      nibble_value[nibble[i] - escaped_lo] = i;
    }
    py::tuple ei = tr.attr("_enc_initial"), di = tr.attr("_dec_initial");
    if (ei.size() == 0 || ei.size() != di.size())
      throw py::value_error("inconsistent transform family states");
    std::vector<std::unordered_map<std::string, int>> realizations(ei.size());
    auto realization = [&](int fi, py::handle obj) {
      std::string key = obj.is_none() ? "" : py::cast<std::string>(obj);
      auto &map = realizations.at(fi);
      auto it = map.find(key);
      if (it != map.end())
        return it->second;
      int id = int(map.size());
      map.emplace(key, id);
      return id;
    };
    for (size_t i = 0; i < ei.size(); ++i) {
      enc_initial.push_back(ei[i].is_none() ? 0 : one_cp(ei[i]));
      dec_initial.push_back(realization(int(i), di[i]));
    }
    py::dict dm = tr.attr("_dec");
    for (auto item : dm) {
      py::tuple e = py::reinterpret_borrow<py::tuple>(item.second);
      int kind = e[0].cast<int>(), fi = e[1].cast<int>();
      if (kind == 0)
        realization(fi, e[2]);
      if (kind == 1) {
        for (auto r : py::reinterpret_borrow<py::dict>(e[2]))
          realization(fi, r.first);
      }
    }
    for (auto &map : realizations)
      render_width = std::max(render_width, map.size());
    renders.assign(slots * render_width, MISSING);
    for (auto item : dm) {
      CP c = one_cp(item.first);
      if (c < escaped_lo || c > escaped_hi)
        throw py::value_error("decode symbol outside range");
      auto &out = dec[c - escaped_lo];
      py::tuple e = py::reinterpret_borrow<py::tuple>(item.second);
      out.kind = e[0].cast<int>();
      out.family = e[1].cast<int>();
      if (out.kind < 0 || out.kind > 5 ||
          ((out.kind <= 2) &&
           (out.family < 0 || size_t(out.family) >= ei.size())))
        throw py::value_error("invalid decode table entry");
      if (out.kind == 0)
        out.payload = realization(out.family, e[2]);
      else if (out.kind == 2)
        out.payload = one_cp(e[2]);
      else if (out.kind == 1) {
        for (auto r : py::reinterpret_borrow<py::dict>(e[2]))
          renders[(c - escaped_lo) * render_width +
                  realization(out.family, r.first)] = one_cp(r.second);
      }
    }
    for (auto item : py::reinterpret_borrow<py::dict>(tr.attr("_enc"))) {
      CP c = one_cp(item.first);
      py::tuple e = py::reinterpret_borrow<py::tuple>(item.second);
      if (c >= escaped_lo && c <= escaped_hi)
        throw py::value_error("source mapping intersects escape range");
      int family = e[0].cast<int>();
      if (family < 0 || size_t(family) >= ei.size())
        throw py::value_error("invalid encode table family");
      enc[c] = {family, e[1].is_none() ? 0 : one_cp(e[1]), one_cp(e[2])};
    }
    py::list starts = tr.attr("_lm_starts"), ends = tr.attr("_lm_ends");
    if (starts.size() != ends.size())
      throw py::value_error("inconsistent frozen Unicode ranges");
    for (size_t i = 0; i < starts.size(); ++i) {
      CP lo = starts[i].cast<CP>(), hi = ends[i].cast<CP>();
      if (lo > hi || hi >= UNICODE_LIMIT)
        throw py::value_error("invalid frozen Unicode range");
      std::fill(leading.begin() + lo, leading.begin() + hi + 1, 1);
    }
    for (auto r : py::reinterpret_borrow<py::tuple>(tr.attr("_nospace"))) {
      py::tuple e = py::reinterpret_borrow<py::tuple>(r);
      CP lo = e[0].cast<CP>(), hi = e[1].cast<CP>();
      if (lo > hi || hi >= UNICODE_LIMIT)
        throw py::value_error("invalid no-space range");
      std::fill(leading.begin() + lo, leading.begin() + hi + 1, 0);
    }
    leading[32] = 1;
  }
  std::string encode_text(const std::string &text) const {
    std::vector<CP> input;
    if (!parse_utf8(text, input))
      throw py::value_error("invalid Unicode input");
    if (input.empty())
      return {};
    std::string out;
    out.reserve(text.size() + 16);
    if (leading[input[0]])
      out.push_back(' ');
    auto state = enc_initial;
    for (CP c : input) {
      if (c >= escaped_lo && c <= escaped_hi) {
        append_cp(out, escape);
        for (int shift = 20; shift >= 0; shift -= 4)
          append_cp(out, nibble[(c >> shift) & 15]);
        continue;
      }
      const auto &e = enc[c];
      if (e.family < 0) {
        append_cp(out, c);
        continue;
      }
      if (e.marker == 0)
        state[e.family] = enc_initial[e.family];
      else if (state[e.family] != e.marker) {
        append_cp(out, e.marker);
        state[e.family] = e.marker;
      }
      append_cp(out, e.atom);
    }
    return out;
  }
  std::string encode(const std::string &text) const {
    py::gil_scoped_release release;
    return encode_text(text);
  }
  std::vector<std::string>
  encode_batch(const std::vector<std::string> &texts) const {
    std::vector<std::string> out(texts.size());
    size_t bytes = 0;
    for (auto &s : texts)
      bytes += s.size();
    {
      py::gil_scoped_release release;
      batch_for(texts.size(), bytes,
                [&](size_t i) { out[i] = encode_text(texts[i]); });
    }
    return out;
  }
  std::shared_ptr<NativeWireDecoder> decoder(const std::string &errors) {
    return std::make_shared<NativeWireDecoder>(shared_from_this(), errors);
  }
  std::string decode_cps(const std::vector<CP> &cps, bool strict) {
    NativeWireDecoder d(shared_from_this(), strict ? "strict" : "replace");
    return d.process(cps, true);
  }
  std::string decode(const std::string &text, const std::string &errors) {
    bool strict = strict_errors(errors);
    py::gil_scoped_release release;
    std::vector<CP> cps;
    if (!parse_utf8(text, cps))
      throw py::value_error("invalid Unicode wire");
    if (!cps.empty() && cps[0] == 32)
      cps.erase(cps.begin());
    return decode_cps(cps, strict);
  }
};

NativeWireDecoder::NativeWireDecoder(std::shared_ptr<NativeTransform> tr,
                                     const std::string &errors)
    : transform(std::move(tr)), state(transform->dec_initial),
      strict(strict_errors(errors)) {}
std::string NativeWireDecoder::process(const std::vector<CP> &input,
                                       bool final) {
  const auto &t = *transform;
  std::vector<CP> combined;
  const std::vector<CP> *ptr = &input;
  if (!pending.empty()) {
    combined = std::move(pending);
    pending.clear();
    combined.insert(combined.end(), input.begin(), input.end());
    ptr = &combined;
  }
  const auto &text = *ptr;
  std::string out;
  out.reserve(text.size() * 3);
  auto bad = [&](const std::string &what) {
    if (strict)
      throw py::value_error("malformed Indic Shift wire: " + what);
    append_cp(out, 0xfffd);
  };
  size_t pos = 0;
  while (pos < text.size()) {
    size_t i = pos;
    CP c = text[pos++];
    if (c < t.escaped_lo || c > t.escaped_hi) {
      append_cp(out, c);
      continue;
    }
    const auto &e = t.dec[c - t.escaped_lo];
    if (e.kind < 0) {
      append_cp(out, c);
      continue;
    }
    if (e.kind == 1) {
      CP cp = t.renders[(c - t.escaped_lo) * t.render_width + state[e.family]];
      if (cp == MISSING)
        bad("symbol " + cp_label(c) + " has no rendering in this state");
      else
        append_cp(out, cp);
    } else if (e.kind == 0)
      state[e.family] = int(e.payload);
    else if (e.kind == 2) {
      append_cp(out, e.payload);
      state[e.family] = t.dec_initial[e.family];
    } else if (e.kind == 3) {
      size_t available = std::min(size_t(6), text.size() - pos), k = 0;
      CP value = 0;
      while (k < available) {
        CP v = text[pos + k];
        if (v < t.escaped_lo || v > t.escaped_hi ||
            t.nibble_value[v - t.escaped_lo] < 0)
          break;
        value = (value << 4) | t.nibble_value[v - t.escaped_lo];
        ++k;
      }
      if (k == 6) {
        if (value >= t.escaped_lo && value <= t.escaped_hi)
          append_cp(out, value);
        else
          bad("escaped value outside the private-use range");
        pos = i + 7;
      } else if (k == available && !final) {
        pending.assign(text.begin() + i, text.end());
        break;
      } else
        bad("truncated escape sequence");
    } else
      bad("unexpected symbol " + cp_label(c));
  }
  return out;
}
std::string NativeWireDecoder::feed(const std::string &text, bool final) {
  py::gil_scoped_release release;
  std::lock_guard<std::mutex> guard(feed_mutex);
  std::vector<CP> cps;
  if (!parse_utf8(text, cps))
    throw py::value_error("invalid Unicode wire");
  return process(cps, final);
}

class NativeByteTable {
  std::vector<std::string> table;
  size_t first;
  std::string name;
  bool indices(py::handle seq, std::vector<size_t> &out,
               const std::string &errors) const {
    if (!PyList_Check(seq.ptr()) && !PyTuple_Check(seq.ptr()))
      return false;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.ptr());
    out.resize(n);
    auto **items = PySequence_Fast_ITEMS(seq.ptr());
    for (Py_ssize_t i = 0; i < n; ++i) {
      PyObject *obj = items[i];
      if (!PyLong_CheckExact(obj))
        return false;
      int overflow = 0;
      long long id = PyLong_AsLongLongAndOverflow(obj, &overflow);
      if (overflow || PyErr_Occurred()) {
        PyErr_Clear();
        return false;
      }
      if (id < 0 || static_cast<size_t>(id) >= table.size())
        throw py::value_error("token id " + std::to_string(id) +
                              " is out of range for " + name + " (0.." +
                              std::to_string(table.size() - 1) + ")");
      if (static_cast<size_t>(id) < first && errors == "strict")
        throw py::value_error(
            "token id " + std::to_string(id) +
            " is a reserved id; encode() never produces ids below " +
            std::to_string(first));
      out[i] = size_t(id);
    }
    return true;
  }
  std::string concatenate(const std::vector<size_t> &ids) const {
    size_t n = 0;
    for (auto i : ids)
      n += table[i].size();
    std::string out;
    out.reserve(n);
    for (auto i : ids)
      out += table[i];
    return out;
  }

public:
  NativeByteTable(py::dict vocab, size_t vocab_size, size_t first_id,
                  std::string tokenizer_name)
      : table(vocab_size), first(first_id), name(std::move(tokenizer_name)) {
    if (first > vocab_size)
      throw py::value_error("reserved token count exceeds vocabulary size");
    std::array<int, 512> reverse;
    reverse.fill(-1);
    std::array<bool, 256> visible{};
    for (int b = 0x21; b < 0x7f; ++b) {
      visible[b] = true;
      reverse[b] = b;
    }
    for (int b = 0xa1; b < 0xad; ++b) {
      visible[b] = true;
      reverse[b] = b;
    }
    for (int b = 0xae; b < 0x100; ++b) {
      visible[b] = true;
      reverse[b] = b;
    }
    int next = 256;
    for (int b = 0; b < 256; ++b)
      if (!visible[b])
        reverse[next++] = b;
    for (size_t i = 0; i < first; ++i)
      table[i] = "\xef\xbf\xbd";
    for (auto item : vocab) {
      size_t id = py::cast<size_t>(item.second);
      if (id < first)
        continue;
      if (id >= table.size())
        throw py::value_error("vocabulary ID out of range");
      std::string surface = py::cast<std::string>(item.first);
      std::vector<CP> cps;
      if (!parse_utf8(surface, cps))
        throw py::value_error("invalid vocabulary Unicode");
      auto &bytes = table[id];
      bytes.reserve(cps.size());
      for (CP c : cps) {
        if (c >= reverse.size() || reverse[c] < 0)
          throw py::value_error("not a byte-level BPE token");
        bytes.push_back(char(reverse[c]));
      }
    }
  }
  py::object id_bytes(py::object seq, const std::string &errors) const {
    strict_errors(errors);
    std::vector<size_t> ids;
    if (!indices(seq, ids, errors))
      return py::none();
    std::string out;
    {
      py::gil_scoped_release release;
      out = concatenate(ids);
    }
    return py::bytes(out);
  }
  py::object decode_batch(py::object batch, std::shared_ptr<NativeTransform> tr,
                          const std::string &errors) const {
    bool strict = strict_errors(errors);
    if (!PyList_Check(batch.ptr()) && !PyTuple_Check(batch.ptr()))
      return py::none();
    Py_ssize_t n = PySequence_Fast_GET_SIZE(batch.ptr());
    auto **items = PySequence_Fast_ITEMS(batch.ptr());
    std::vector<std::vector<size_t>> ids(n);
    size_t bytes = 0;
    for (Py_ssize_t i = 0; i < n; ++i) {
      if (!indices(py::handle(items[i]), ids[i], errors))
        return py::none();
      for (auto id : ids[i])
        bytes += table[id].size();
    }
    std::vector<std::string> out(n);
    std::vector<uint8_t> valid(n, 1);
    {
      py::gil_scoped_release release;
      batch_for(n, bytes, [&](size_t i) {
        auto wire = concatenate(ids[i]);
        std::vector<CP> cps;
        if (!parse_utf8(wire, cps)) {
          valid[i] = 0;
          return;
        }
        if (!cps.empty() && cps[0] == 32)
          cps.erase(cps.begin());
        out[i] = tr->decode_cps(cps, strict);
      });
    }
    if (std::find(valid.begin(), valid.end(), uint8_t(0)) != valid.end())
      return py::none();
    return py::cast(out);
  }
};
PYBIND11_MODULE(_indic_shift_native, m) {
  m.doc() = "Compiled exact IndicShift transforms and byte lookup; no "
            "vocabulary changes";
  py::class_<NativeTransform, std::shared_ptr<NativeTransform>>(
      m, "NativeTransform")
      .def(py::init<py::object>())
      .def("encode", &NativeTransform::encode)
      .def("encode_batch", &NativeTransform::encode_batch)
      .def("decode", &NativeTransform::decode, py::arg("wire"),
           py::arg("errors") = "strict")
      .def("decoder", &NativeTransform::decoder);
  py::class_<NativeWireDecoder, std::shared_ptr<NativeWireDecoder>>(
      m, "NativeWireDecoder")
      .def("feed", &NativeWireDecoder::feed, py::arg("text"),
           py::arg("final") = false);
  py::class_<NativeByteTable>(m, "NativeByteTable")
      .def(py::init<py::dict, size_t, size_t, std::string>())
      .def("id_bytes", &NativeByteTable::id_bytes)
      .def("decode_batch", &NativeByteTable::decode_batch);
  m.attr("__version__") = "0.1.0";
}

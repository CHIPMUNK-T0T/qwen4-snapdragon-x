// 受け付けられない要求。HTTP の番号と、OpenAI の API のエラーの中身
#pragma once
#include <string>

namespace qwen4 {
struct Refused {
    int status;
    std::string message, param = {}, code = {};
};
}

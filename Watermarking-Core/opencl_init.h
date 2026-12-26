#pragma once
#define CL_HPP_MINIMUM_OPENCL_VERSION 200
#define CL_HPP_TARGET_OPENCL_VERSION 300
#define CL_HPP_ENABLE_EXCEPTIONS

/*!
 *  \brief  OpenCL target version configuration and C++ bindings header inclusion
 *  \author Dimitris Karatzas
 */

#include <CL/opencl.hpp>
#include <stdexcept>
#include <string>

namespace cl_utils {
class DriverError : public std::runtime_error {
  public:
    DriverError(const cl_int code, const std::string& operation) : std::runtime_error(operation + " failed with OpenCL error " + std::to_string(code)), code(code) {}
    const cl_int code;
};

// throws the error of a failed command
inline bool isFinished(const cl::Event& event, const std::string& operation) {
    const cl_int status = event.getInfo<CL_EVENT_COMMAND_EXECUTION_STATUS>();
    if (status < 0)
        throw DriverError(status, operation);
    return status == CL_COMPLETE;
}

inline void waitFor(const cl::Event& event, const std::string& operation) {
    const cl_event handle = event();
    const cl_int status = clWaitForEvents(1, &handle);
    if (status != CL_SUCCESS && !isFinished(event, operation))
        throw DriverError(status, operation);
}
} // namespace cl_utils

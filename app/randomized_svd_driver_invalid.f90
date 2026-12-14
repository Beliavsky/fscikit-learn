program randomized_svd_driver_invalid
 use sklearn_common,only:dp
 use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
 use sklearn_economy_svd,only:economy_svd_right
 implicit none
 character(40)::argument
 real(dp)::x(2,2)
 real(dp),allocatable::empty(:,:),s(:),vt(:,:)
 type(randomized_svd_result)::out
 call get_command_argument(1,argument);x=1
 select case(trim(argument))
 case('driver');out=randomized_svd(x,1,svd_lapack_driver='unknown')
 case('case');out=randomized_svd(x,1,svd_lapack_driver='GESVD')
 case('padding');out=randomized_svd(x,1,svd_lapack_driver='gesvd ')
 case('empty');allocate(empty(0,2));out=randomized_svd(empty,1,flip_sign=.false.,svd_lapack_driver='bad')
 case('internal');call economy_svd_right(x,s,vt,lapack_driver='bad')
 case default;stop 2
 end select
 stop 2
end program

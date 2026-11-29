program reference_spd_datasets_driver
  use sklearn_common, only: dp,require
  use sklearn_datasets, only: make_spd_matrix
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_nystroem_svd, only: kernel_svd
  implicit none
  type(legacy_random_state) :: rng,control
  real(dp), allocatable :: x(:,:),a(:,:),gram(:,:),u(:,:),v(:,:),s(:),diagonal(:),copy(:,:)
  real(dp) :: ignored,next
  integer :: cases,c,n,seed,skip,mode,i,j,status
  character(24) :: arg
  call get_command_argument(1,arg)
  if(len_trim(arg)>0) then
    select case(trim(arg))
    case('zero');x=make_spd_matrix(0,0)
    case('negative');x=make_spd_matrix(-1,0)
    case('seed');x=make_spd_matrix(2,-1)
    case('state_zero');call rng%seed(0);x=make_spd_matrix(0,rng)
    end select
    stop
  end if
  read(*,*) cases
  do c=1,cases
    read(*,*) n,seed,skip,mode
    call rng%seed(seed)
    do i=1,skip
      ignored=rng%uniform()
    end do
    control=rng
    if(allocated(a)) deallocate(a,gram,u,v,s,diagonal)
    allocate(a(n,n),gram(n,n),u(n,n),v(n,n),s(n),diagonal(n))
    do i=1,n
      do j=1,n
        a(i,j)=control%uniform()
      end do
    end do
    gram=matmul(transpose(a),a);call kernel_svd(gram,u,s,v,status,100)
    call require(status==0,'reference SPD basis SVD failed')
    do i=1,n
      diagonal(i)=control%uniform()
    end do
    if(mode==0) then
      x=make_spd_matrix(n,seed);copy=make_spd_matrix(n,seed)
      next=control%uniform()
    else
      x=make_spd_matrix(n,rng);next=rng%uniform()
      control=rng;copy=make_spd_matrix(n,control)
      control=rng
      call require(all(copy==make_spd_matrix(n,control)),'copied advancing RNG reproducibility')
      copy=x
    end if
    write(*,*) 'BEGIN'
    write(*,'(a,*(es26.17e3,1x))') 'matrix ',((x(i,j),j=1,n),i=1,n)
    write(*,'(a,*(es26.17e3,1x))') 'basis ',((v(i,j),j=1,n),i=1,n)
    write(*,'(a,*(es26.17e3,1x))') 'singular ',s
    write(*,'(a,*(es26.17e3,1x))') 'diagonal ',diagonal
    write(*,'(a,es26.17e3)') 'next ',next
    write(*,'(a,i0)') 'repeat_identity ',merge(1,0,all(x==copy))
    write(*,*) 'END'
  end do
end program

program reference_forest_rng_decode
 use sklearn_common,only:dp,require
 use sklearn_legacy_rng,only:legacy_random_state
 use iso_fortran_env,only:int8
 implicit none
 type(legacy_random_state)::state
 integer(int8),allocatable::bytes(:)
 integer::input,output,cases,index,stream,n,j
 character(512)::path
 character(32)::key
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)cases
 do index=0,cases-1
  do stream=1,2
   read(input,*)n
   call require(n==storage_size(state)/8,'forest snapshot RNG representation size mismatch')
   allocate(bytes(n));read(input,*)bytes;state=transfer(bytes,state);deallocate(bytes)
   do j=1,3
    if(stream==1)then
     write(key,'(i0,a,i0)')index,'_tail',j
    else
     write(key,'(i0,a,i0)')index,'_other',j
    end if
    write(output,'(a,1x,*(es25.17e3,1x))')trim(key),[state%normal(),state%uniform(),real(state%raw_uint32(),dp)]
   end do
  end do
 end do
 close(input);close(output)
end program

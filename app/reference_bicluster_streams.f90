program reference_bicluster_streams
 use sklearn_common,only:dp
 use sklearn_datasets,only:make_biclusters,make_checkerboard
 use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
 use iso_fortran_env,only:int64
 implicit none
 type(legacy_random_state),target::rng,other
 type(legacy_random_state),pointer::chosen
 real(dp),allocatable::x(:,:)
 logical,allocatable::rows(:,:),cols(:,:)
 integer::input,output,steps,cache,step,kind,n,p,kr,kc,selected,shuf,seed,j
 integer(int64)::seed64
 real(dp)::noise,low,high,discard
 character(512)::path
 character(32)::stage,key
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 read(input,*)steps,seed64,cache
 call seed_legacy_uint32(rng,seed64);call other%seed(123)
 if(cache==1)discard=rng%normal()
 do step=1,steps
  read(input,*)kind,n,p,kr,kc,selected,shuf,noise,low,high
  write(stage,'(i0,a)')step,'_'
  if(selected==0)then
   seed=7
   select case(kind)
   case(0);call make_biclusters([n,p],kr,x,rows,cols,noise,low,high,shuf==1,seed)
   case(1);call make_checkerboard([n,p],kr,x,rows,cols,noise,low,high,shuf==1,seed)
   case(2);call make_checkerboard([n,p],[kr,kc],x,rows,cols,noise,low,high,shuf==1,seed)
   end select
  else
   chosen=>rng;if(selected==2)chosen=>other
   select case(kind)
   case(0);call make_biclusters([n,p],kr,x,rows,cols,noise,low,high,shuf==1,-1,chosen)
   case(1);call make_checkerboard([n,p],kr,x,rows,cols,noise,low,high,shuf==1,-1,chosen)
   case(2);call make_checkerboard([n,p],[kr,kc],x,rows,cols,noise,low,high,shuf==1,-1,chosen)
   end select
  end if
  call vector('data',reshape(transpose(x),[size(x)]))
  call vector('rows',reshape(transpose(real(merge(1,0,rows),dp)),[size(rows)]))
  call vector('cols',reshape(transpose(real(merge(1,0,cols),dp)),[size(cols)]))
  call vector('metadata',real([n,p,size(rows,1)],dp))
  do j=1,3
   write(key,'(a,i0)')'tail',j
   call vector(trim(key),[rng%normal(),rng%uniform(),real(rng%raw_uint32(),dp)])
   write(key,'(a,i0)')'other',j
   call vector(trim(key),[other%normal(),other%uniform(),real(other%raw_uint32(),dp)])
  end do
 end do
 close(input);close(output)
contains
 subroutine vector(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(output,'(a,1x,*(es25.17e3,1x))')trim(stage)//name,a
 end subroutine
end program
